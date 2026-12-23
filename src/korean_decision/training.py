"""Small resumable PyTorch runner. No test/calibration data enter model selection."""

from dataclasses import asdict, dataclass
import copy
import json
from importlib.metadata import version
import math
import os
from pathlib import Path
import random
import platform
import time
import torch
from .files import replace_file
from .model import decision_loss
from .records import manifest
from .evaluation import metrics


# Menyimpan JSON melalui file sementara agar file tujuan tidak tertulis setengah saat
# proses terhenti.
def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    replace_file(temporary, path)


# Menyalin tensor dan struktur data ke CPU agar checkpoint tidak bergantung pada memori
# GPU yang masih aktif.
def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return copy.deepcopy(value)


# Membaca checkpoint proyek dengan pemuatan terbatas dan memeriksa versi formatnya.
def load_checkpoint(path):
    # Load only trusted project checkpoints; restricted deserialization stays on.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 4:
        raise ValueError("unsupported checkpoint")
    return checkpoint


# Memuat bobot penuh atau adapter saja setelah memeriksa asal backbone dan daftar tensor.
def load_model_weights(model, checkpoint):
    kind = checkpoint.get("weights_kind", "full")
    if kind == "full":
        model.load_state_dict(checkpoint["model"], strict=True)
        return
    if kind != "trainable_only" or not hasattr(model, "checkpoint_state"):
        raise ValueError("unsupported checkpoint weight format")
    previous = checkpoint["experiment"].get("backbone", {})
    current = model.encoder.provenance
    for field in ("checkpoint", "revision", "resolved_revision", "load_dtype"):
        if previous.get(field) != current.get(field):
            raise ValueError("adapter checkpoint backbone identity mismatch")
    expected, expected_kind = model.checkpoint_state()
    if expected_kind != "trainable_only" or set(expected) != set(checkpoint["model"]):
        raise ValueError("adapter checkpoint tensor names differ")
    result = model.load_state_dict(checkpoint["model"], strict=False)
    if result.unexpected_keys:
        raise ValueError("unexpected adapter tensors")


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 10
    batch_size: int = 1
    accumulation: int = 8
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    patience: int = 3
    min_delta: float = 0.0
    clip_norm: float = 1.0
    checkpoint_every: int = 20
    seed: int = 42
    device: str = "cuda"
    amp: str = "bf16"

    # Memeriksa pengaturan training agar ukuran batch, learning rate, device, dan mixed
    # precision saling sesuai.
    def __post_init__(self):
        for key in (
            "epochs",
            "batch_size",
            "accumulation",
            "patience",
            "checkpoint_every",
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be nonnegative integer")
        for key in ("learning_rate", "weight_decay", "min_delta", "clip_norm"):
            value = getattr(self, key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"invalid {key}")
        if self.learning_rate <= 0 or self.clip_norm <= 0:
            raise ValueError("learning_rate/clip_norm must be positive")
        if self.device not in ("cpu", "cuda") or self.amp not in (
            "none",
            "bf16",
            "fp16",
        ):
            raise ValueError("invalid device/AMP mode")
        if self.device == "cpu" and self.amp != "none":
            raise ValueError("CPU runner requires amp=none")


# Mengatur seed Python dan PyTorch agar percobaan dapat diulang dengan urutan acak yang
# sama.
def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Mengambil skor model tanpa gradien dan membuang posisi pilihan kosong dari hasil yang
# disimpan.
def predict(model, rows, make_batch, *, device="cpu", batch_size=1):
    """FP32 prediction by default; strip padded candidates before persisting."""
    if type(batch_size) is not int or batch_size < 1 or not rows:
        raise ValueError("nonempty rows and positive batch_size required")
    model.eval()
    result = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start : start + batch_size]
            batch = {
                key: value.to(device) for key, value in make_batch(batch_rows).items()
            }
            output = model(**batch)
            for row, scores, mask in zip(
                batch_rows, output.logits, output.candidate_mask
            ):
                logits = scores[mask].float().cpu().tolist()
                if len(logits) != len(row["options"]):
                    raise ValueError("candidate count changed during collation")
                result.append(
                    dict(
                        id=row["id"],
                        group_id=row["group_id"],
                        source=row["source"],
                        target=row["target"],
                        logits=logits,
                        prediction=max(range(len(logits)), key=logits.__getitem__),
                        **{
                            key: row[key]
                            for key in ("pair_id", "category")
                            if key in row
                        },
                    )
                )
    return result


class Trainer:
    # Menyiapkan model, data, optimizer, scaler, dan catatan progres untuk satu
    # eksperimen training.
    def __init__(
        self,
        model,
        make_batch,
        train_rows,
        selection_rows,
        config,
        run_dir,
        *,
        experiment=None,
    ):
        if not isinstance(config, TrainConfig):
            raise TypeError("TrainConfig required")
        self.config, self.directory = config, Path(run_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        if config.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback")
        if config.amp == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 unavailable; select fp16/none explicitly")
        self.provenance = manifest(
            {"train": train_rows, "selection": selection_rows},
        )
        self.model, self.make_batch = model, make_batch
        self.train_rows, self.selection_rows = train_rows, selection_rows
        self.experiment = copy.deepcopy(experiment or {})
        self.experiment["design"] = copy.deepcopy(model.design)
        model.configure_training()
        model.to(config.device)
        self.optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            foreach=False,
        )
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=config.device == "cuda" and config.amp == "fp16"
        )
        self.state = dict(
            epoch=0,
            cursor=0,
            order=None,
            global_step=0,
            best_nll=None,
            bad_epochs=0,
            history=[],
            loss_sum=0.0,
            examples=0,
            completed=False,
        )

    # Mengaktifkan mode training sambil menjaga encoder yang dibekukan tetap dalam mode
    # evaluasi.
    def _train_mode(self):
        self.model.train()

    # Menyimpan bobot, optimizer, keadaan acak, dan progres secara aman agar training
    # bisa dilanjutkan.
    def save(self, name):
        weights = self.model.state_dict()
        weights_kind = "full"
        if hasattr(self.model, "checkpoint_state"):
            weights, weights_kind = self.model.checkpoint_state()
        checkpoint = dict(
            format_version=4,
            weights_kind=weights_kind,
            model=cpu_tree(weights),
            optimizer=cpu_tree(self.optimizer.state_dict()),
            scaler=self.scaler.state_dict(),
            scheduler=None,
            state=copy.deepcopy(self.state),
            config=asdict(self.config),
            model_config=asdict(self.model.config),
            experiment=self.experiment,
            data=self.provenance,
            rng=dict(
                python=random.getstate(),
                cpu=torch.get_rng_state(),
                cuda=(
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
                ),
            ),
            software=dict(
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                python=platform.python_version(),
                transformers=version("transformers"),
            ),
        )
        path = self.directory / name
        temporary = path.with_name(path.name + ".tmp")
        torch.save(checkpoint, temporary)
        replace_file(temporary, path)

    # Memulihkan checkpoint setelah memastikan data dan pengaturan cocok dengan
    # eksperimen yang sedang dijalankan.
    def resume(self, path):
        checkpoint = load_checkpoint(path)
        expected, previous = asdict(self.config), dict(checkpoint["config"])
        # CPU/GPU portability is allowed. Different precision is a different run.
        expected.pop("device")
        previous.pop("device")
        if (
            expected != previous
            or checkpoint["data"] != self.provenance
            or checkpoint["experiment"] != self.experiment
        ):
            raise ValueError("resume configuration/data/experiment mismatch")
        if checkpoint["model_config"] != asdict(self.model.config):
            raise ValueError("resume model configuration mismatch")
        load_model_weights(self.model, checkpoint)
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scaler.load_state_dict(checkpoint["scaler"])
        self.state = checkpoint["state"]
        random.setstate(checkpoint["rng"]["python"])
        torch.set_rng_state(checkpoint["rng"]["cpu"])
        if self.config.device == "cuda" and checkpoint["rng"]["cuda"]:
            if len(checkpoint["rng"]["cuda"]) != torch.cuda.device_count():
                raise ValueError("CUDA RNG topology changed")
            torch.cuda.set_rng_state_all(checkpoint["rng"]["cuda"])

    # Mengatur urutan training, penyimpanan berkala, evaluasi tiap epoch, dan
    # penghentian awal.
    def fit(self, *, resume=None, stop_after_steps=None):
        if stop_after_steps is not None and (
            type(stop_after_steps) is not int or stop_after_steps < 1
        ):
            raise ValueError(
                "stop_after_steps must be a positive absolute optimizer-step budget"
            )
        if resume is None:
            if any(
                (self.directory / name).exists()
                for name in ("last.pt", "best.pt", "partial.pt")
            ):
                raise FileExistsError(
                    "run directory contains checkpoints; use resume or a new directory"
                )
            seed_everything(self.config.seed)
            self.save("last.pt")
        else:
            self.resume(resume)
        started = time.perf_counter()
        if self.config.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        try:
            while (
                self.state["epoch"] < self.config.epochs and not self.state["completed"]
            ):
                if (
                    stop_after_steps is not None
                    and self.state["global_step"] >= stop_after_steps
                ):
                    self.save("partial.pt")
                    return self._report("partial", started)
                if self.state["order"] is None:
                    generator = torch.Generator().manual_seed(
                        self.config.seed + self.state["epoch"]
                    )
                    self.state["order"] = torch.randperm(
                        len(self.train_rows), generator=generator
                    ).tolist()
                order = self.state["order"]
                while self.state["cursor"] < len(order):
                    self._train_one_step(order)
                    if self.state["global_step"] % self.config.checkpoint_every == 0:
                        self.save("last.pt")
                    if (
                        stop_after_steps is not None
                        and self.state["global_step"] >= stop_after_steps
                    ):
                        self.save("partial.pt")
                        return self._report("partial", started)
                self._finish_epoch()
            return self._report("completed", started)
        except BaseException as error:
            # A mid-step interruption can leave partial optimizer writes. Retain
            # the last atomic safe checkpoint; never overwrite it with torn state.
            self._report(
                "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                started,
                error=type(error).__name__ + ": " + str(error),
            )
            raise

    # Mengumpulkan gradien dari beberapa batch kecil sebelum melakukan satu pembaruan
    # optimizer.
    def _train_one_step(self, order):
        """Use small batches to make one optimizer update."""
        self._train_mode()
        begin = self.state["cursor"]
        end = min(
            len(order),
            begin + self.config.batch_size * self.config.accumulation,
        )
        indices = order[begin:end]
        self.optimizer.zero_grad(set_to_none=True)
        window_loss = 0.0
        for start in range(0, len(indices), self.config.batch_size):
            batch_rows = [
                self.train_rows[index]
                for index in indices[start : start + self.config.batch_size]
            ]
            batch = {
                key: value.to(self.config.device)
                for key, value in self.make_batch(batch_rows).items()
            }
            targets = torch.tensor(
                [row["target"] for row in batch_rows],
                device=self.config.device,
            )
            number_type = torch.bfloat16 if self.config.amp == "bf16" else torch.float16
            with torch.autocast(
                self.config.device,
                dtype=number_type,
                enabled=self.config.amp != "none",
            ):
                loss = decision_loss(self.model(**batch), targets)
                # Weight by actual examples, including the final short window.
                weighted_loss = loss * (len(batch_rows) / len(indices))
            self.scaler.scale(weighted_loss).backward()
            window_loss += float(loss.detach()) * len(batch_rows)
        self._update_weights()
        self.state.update(
            cursor=end,
            global_step=self.state["global_step"] + 1,
            loss_sum=self.state["loss_sum"] + window_loss,
            examples=self.state["examples"] + len(indices),
        )

    # Memeriksa dan membatasi gradien sebelum optimizer mengubah bobot agar nilai tidak
    # valid tidak diteruskan.
    def _update_weights(self):
        """Check gradients before letting the optimizer change weights."""
        self.scaler.unscale_(self.optimizer)
        for name, parameter in self.model.named_parameters():
            if parameter.requires_grad and (
                parameter.grad is None or not torch.isfinite(parameter.grad).all()
            ):
                raise FloatingPointError(f"missing/nonfinite gradient: {name}")
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config.clip_norm,
            error_if_nonfinite=True,
        )
        self.scaler.step(self.optimizer)
        self.scaler.update()

    # Menilai data selection, memperbarui hitungan early stopping, dan menyimpan
    # checkpoint epoch.
    def _finish_epoch(self):
        """Check selection loss, then save progress and early-stopping state."""
        predictions = predict(
            self.model,
            self.selection_rows,
            self.make_batch,
            device=self.config.device,
            batch_size=self.config.batch_size,
        )
        scores = metrics(
            [row["logits"] for row in predictions],
            [row["target"] for row in predictions],
        )
        improved = (
            self.state["best_nll"] is None
            or scores["nll"] < self.state["best_nll"] - self.config.min_delta
        )
        self.state["bad_epochs"] = 0 if improved else self.state["bad_epochs"] + 1
        if improved:
            self.state["best_nll"] = scores["nll"]
        self.state["history"].append(
            dict(
                epoch=self.state["epoch"] + 1,
                train_nll=self.state["loss_sum"] / self.state["examples"],
                selection=scores,
                optimizer_steps=self.state["global_step"],
            )
        )
        self.state.update(
            epoch=self.state["epoch"] + 1,
            cursor=0,
            order=None,
            loss_sum=0.0,
            examples=0,
        )
        self.state["completed"] = (
            self.state["epoch"] >= self.config.epochs
            or self.state["bad_epochs"] >= self.config.patience
        )
        if improved:
            self.save("best.pt")
        self.save("last.pt")
        atomic_json(self.directory / "history.json", self.state["history"])

    # Menyimpan ringkasan progres, waktu, parameter, dan memori GPU jika tersedia agar
    # proses dapat diaudit.
    def _report(self, status, started, error=None):
        if self.config.device == "cuda":
            torch.cuda.synchronize()
        report = dict(
            status=status,
            segment_seconds=time.perf_counter() - started,
            epoch=self.state["epoch"],
            global_step=self.state["global_step"],
            best_selection_nll=self.state["best_nll"],
            config=asdict(self.config),
            parameters=sum(parameter.numel() for parameter in self.model.parameters()),
            trainable_parameters=sum(
                parameter.numel()
                for parameter in self.model.parameters()
                if parameter.requires_grad
            ),
            device=self.config.device,
            error=error,
            evaluation_precision=getattr(self.model, "evaluation_precision", "fp32"),
            resume_note="Resume an atomic last.pt or orderly partial.pt; mid-step state is not saved.",
        )
        if self.config.device == "cuda":
            torch.cuda.synchronize()
            report.update(
                gpu=torch.cuda.get_device_name(),
                cuda=torch.version.cuda,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            )
        atomic_json(self.directory / "run_report.json", report)
        return report
