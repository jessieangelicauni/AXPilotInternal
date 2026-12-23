"""Resumable compact frozen-feature cache and trainable heads for the full study."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import torch
from torch import nn
from torch.nn import functional as functions
from .config import ModelConfig
from .controls import LinearClassifier, SimpleAdapter, LoReFTControl
from .evaluation import metrics, fit_temperature
from .frozen import save_tensors
from .model import DecisionOutput
from .prompts import tokenize_choices, PROMPT_VERSION
from .qwen import load_qwen3, QwenDecisionModel, QWEN_CHECKPOINT, QWEN_REVISION
from .records import manifest
from .training import atomic_json
from .validation import finite, masked_softmax


# Membuat identitas isi konfigurasi supaya cache dan hasil tidak tercampur.
def identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


# Membaca identitas berkas untuk mengikat evaluasi pada checkpoint yang dipilih.
def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# Mengukur memori puncak proses bila sistem menyediakan peak working set.
def memory_report():
    import os

    try:
        import psutil

        info = psutil.Process(os.getpid()).memory_info()
        return dict(
            rss_bytes=info.rss,
            process_lifetime_peak_rss_bytes=getattr(info, "peak_wset", None),
            note="OS process-lifetime peak, not isolated phase peak",
        )
    except ImportError:
        return dict(
            rss_bytes=None,
            process_lifetime_peak_rss_bytes=None,
            note="psutil unavailable",
        )


# Memastikan potongan fitur cocok dengan sumber, urutan contoh, ukuran, dan nilai finite.
def validate_chunk(chunk, rows, source_id, hidden_size):
    if chunk.get("source_id") != source_id or chunk.get("rows_id") != identity(rows):
        raise ValueError("cache chunk source or examples differ")
    values = chunk.get("features")
    if (
        not isinstance(values, torch.Tensor)
        or values.shape != (len(rows), hidden_size)
        or values.dtype != torch.float32
        or values.device.type != "cpu"
        or values.requires_grad
    ):
        raise ValueError("invalid cached final vectors")
    finite(values, "cached final vectors")
    return values


# Menyimpan hanya vektor terakhir per contoh dan melanjutkan dari potongan cache yang aman.
def build_cache(folder, partitions, *, device="cpu", max_length=4096, batch_size=4):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if set(partitions) not in ({"train", "selection"}, {"calibration", "test"}):
        raise ValueError("cache phases must separate fitting from final evaluation")
    counts = {len(row["options"]) for rows in partitions.values() for row in rows}
    if len(counts) != 1:
        raise ValueError("this full-data cache requires a fixed label count per task")
    source = dict(
        checkpoint=QWEN_CHECKPOINT,
        revision=QWEN_REVISION,
        load_dtype="float32",
        max_length=max_length,
        prompt=PROMPT_VERSION,
        lora_rank=0,
        data=manifest(partitions),
        cache_batch_size=batch_size,
        device=device,
    )
    source_id = identity(source)
    source_path = folder / "source.json"
    if source_path.exists():
        if json.loads(source_path.read_text(encoding="utf-8")) != source:
            raise ValueError("cache source settings or splits changed")
    else:
        atomic_json(source_path, source)
    index_path = folder / "index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        if index["source_id"] != source_id:
            raise ValueError("cache index source mismatch")
    else:
        index = dict(
            source_id=source_id,
            source=source,
            chunks={},
            model_load_seconds=0.0,
            tokenization_seconds=0.0,
            forward_seconds=0.0,
            serialization_seconds=0.0,
            note="Completed chunks retained across interruption; an interrupted in-flight chunk may add uncounted retry cost. Wall-session logs retain total cost.",
        )
    model = None
    captured = {}
    for split, rows in partitions.items():
        for start in range(0, len(rows), batch_size):
            selected = rows[start : start + batch_size]
            name = f"{split}_{start:06d}.pt"
            path = folder / name
            if path.exists() and name in index["chunks"]:
                if checksum(path) != index["chunks"][name]["sha256"]:
                    raise ValueError("saved cache chunk changed")
                chunk = torch.load(path, map_location="cpu", weights_only=True)
                validate_chunk(
                    chunk, selected, source_id, index["model_config"]["hidden_size"]
                )
                index["chunks"][name] = dict(
                    sha256=checksum(path), examples=len(selected)
                )
                continue
            if model is None:
                started = time.perf_counter()
                encoder, tokenizer = load_qwen3(
                    local_files_only=True,
                    max_length=max_length,
                    load_dtype="float32",
                    gradient_checkpointing=False,
                )
                model = (
                    QwenDecisionModel(encoder, variant="baseline", lora_rank=0)
                    .to(device)
                    .eval()
                )
                if any(p.requires_grad for p in model.parameters()):
                    raise RuntimeError("cache source must be frozen")
                index["model_config"] = asdict(model.config)
                index["parameters"] = sum(p.numel() for p in model.parameters())
                index["model_load_seconds"] += time.perf_counter() - started

                # Memeriksa vektor cache menggunakan hasil scorer model penuh yang terpisah.
                def capture(module, inputs, output):
                    captured["hidden"] = output.detach()

                model.encoder.register_forward_hook(capture)
                atomic_json(index_path, index)
            started = time.perf_counter()
            batch = tokenize_choices(
                tokenizer,
                [r["state"] for r in selected],
                [r["question"] for r in selected],
                [r["options"] for r in selected],
                max_length=max_length,
                device=device,
            )
            index["tokenization_seconds"] += time.perf_counter() - started
            if device == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.no_grad():
                reference = model(**batch)
                hidden = captured.pop("hidden")
                positions = torch.arange(hidden.shape[1], device=device).expand(
                    hidden.shape[:2]
                )
                last = (
                    positions.masked_fill(~batch["attention_mask"], -1).max(-1).values
                )
                features = (
                    hidden[torch.arange(len(selected), device=device), last]
                    .float()
                    .cpu()
                    .clone()
                )
                weights = (
                    model.encoder.backbone.get_input_embeddings()
                    .weight[batch["label_ids"]]
                    .float()
                    .cpu()
                )
                replay = functions.linear(features, weights).masked_fill(
                    ~batch["candidate_mask"].cpu(), 0
                )
                torch.testing.assert_close(
                    replay, reference.logits.cpu(), atol=1e-4, rtol=1e-5
                )
            if device == "cuda":
                torch.cuda.synchronize()
            index["forward_seconds"] += time.perf_counter() - started
            if "answer_weights" not in index:
                # Bobot label disimpan sebagai tensor terpisah agar index JSON tetap mudah dibaca.
                save_tensors(folder / "answer_weights.pt", weights)
                index["answer_weights"] = "answer_weights.pt"
            else:
                previous = torch.load(folder / "answer_weights.pt", weights_only=True)
                torch.testing.assert_close(
                    previous[: len(weights)], weights, rtol=0, atol=0
                )
                if len(weights) > len(previous):
                    save_tensors(folder / "answer_weights.pt", weights)
            started = time.perf_counter()
            save_tensors(
                path,
                dict(
                    source_id=source_id, rows_id=identity(selected), features=features
                ),
            )
            index["serialization_seconds"] += time.perf_counter() - started
            index["chunks"][name] = dict(sha256=checksum(path), examples=len(selected))
            index["memory"] = memory_report()
            index["answer_weights_sha256"] = checksum(folder / "answer_weights.pt")
            atomic_json(index_path, index)
            if start % (batch_size * 16) == 0:
                print(
                    f"cache {folder.name}/{split}: {start+len(selected)}/{len(rows)}",
                    flush=True,
                )
    index["complete"] = True
    index["cache_bytes"] = sum(p.stat().st_size for p in folder.glob("*.pt"))
    atomic_json(index_path, index)
    return index


# Memuat fitur sesuai ID asli dan memeriksa seluruh checksum sebelum dipakai fitting.
def read_cache(folder, partitions):
    folder = Path(folder)
    index = json.loads((folder / "index.json").read_text())
    if not index.get("complete") or index["source"]["data"] != manifest(partitions):
        raise ValueError("incomplete cache or data mismatch")
    table = {}
    step = index["source"]["cache_batch_size"]
    for split, rows in partitions.items():
        for start in range(0, len(rows), step):
            name = f"{split}_{start:06d}.pt"
            path = folder / name
            if checksum(path) != index["chunks"][name]["sha256"]:
                raise ValueError("cache bytes changed")
            values = validate_chunk(
                torch.load(path, weights_only=True),
                rows[start : start + step],
                index["source_id"],
                index["model_config"]["hidden_size"],
            )
            for row, value in zip(rows[start : start + step], values):
                table[row["id"]] = value
    if checksum(folder / "answer_weights.pt") != index["answer_weights_sha256"]:
        raise ValueError("cached label weights changed")
    weights = torch.load(folder / "answer_weights.pt", weights_only=True)
    finite(weights, "cached label weights")
    return index, table, weights


class CachedHead(nn.Module):
    # Memasang head pada fitur final asli; tidak menyimpan bobot Qwen dalam checkpoint head.
    def __init__(self, config, weights, variant):
        super().__init__()
        self.config = config
        self.design = dict(
            version="empirical-head-v1",
            variant=variant,
            readout="copied linear or fixed label embeddings",
            rank=16,
        )
        self.variant = variant
        self.register_buffer("answer_weights", weights.clone())
        self.register_buffer("temperature", torch.tensor(1.0))
        if variant == "linear":
            self.head = LinearClassifier(config, weights)
        elif variant == "adapter":
            self.head = SimpleAdapter(config, 16)
        elif variant == "loreft":
            self.head = LoReFTControl(config, 16)
        elif variant == "readout":
            self.head = None
        else:
            raise ValueError("unknown empirical head")
        self.evaluation_precision = (
            "FP32 cached final features and FP32 head; deployment needs Qwen"
        )

    # Memastikan hanya head menjadi trainable; label embedding tetap beku.
    def configure_training(self):
        if self.head is not None:
            self.head.requires_grad_(True)

    # Menghitung skor head tanpa token-context gate atau pemanggilan backbone lagi.
    def forward(self, features, candidate_mask):
        if features.ndim != 3 or features.shape[1:] != (1, self.config.hidden_size):
            raise ValueError("expected batch x 1 x hidden features")
        if candidate_mask.dtype != torch.bool or candidate_mask.shape != (
            len(features),
            len(self.answer_weights),
        ):
            raise ValueError("invalid candidate mask")
        if isinstance(self.head, LinearClassifier):
            logits = self.head(features)
        else:
            if self.head is not None:
                # Adapter tidak membaca konteks; satu posisi ini hanya memenuhi validasi bentuk.
                mask = torch.ones(
                    features.shape[:2], device=features.device, dtype=torch.bool
                )
                segments = mask.long()
                features = self.head(features, features, mask, segments).features
            logits = functions.linear(features[:, 0], self.answer_weights)
        logits = logits.masked_fill(~candidate_mask, 0)
        finite(logits, "empirical head logits")
        probabilities = masked_softmax(logits / self.temperature, candidate_mask)
        return DecisionOutput(
            logits, probabilities, candidate_mask, probabilities.argmax(-1), None
        )


# Menyatukan fitur berdasarkan ID, bukan target, sehingga urutan batch dapat diacak aman.
def cached_batch(rows, table, answer_count):
    features = torch.stack([table[row["id"]] for row in rows]).unsqueeze(1)
    candidates = (
        torch.arange(answer_count)[None]
        < torch.tensor([len(row["options"]) for row in rows])[:, None]
    )
    return dict(features=features, candidate_mask=candidates)


# Menambahkan macro-F1 pada metrik probabilitas tanpa mengganti definisi target.
def score(logits, targets, temperature=1.0):
    result = metrics(logits, targets, temperature=temperature)
    predictions = [max(range(len(row)), key=row.__getitem__) for row in logits]
    labels = range(max(len(row) for row in logits))
    f1 = []
    for label in labels:
        tp = sum(p == label and y == label for p, y in zip(predictions, targets))
        fp = sum(p == label and y != label for p, y in zip(predictions, targets))
        fn = sum(p != label and y == label for p, y in zip(predictions, targets))
        f1.append(2 * tp / max(1, 2 * tp + fp + fn))
    result["macro_f1"] = sum(f1) / len(f1)
    return result


class FullHead(nn.Module):
    # Memasang head pada forward Qwen penuh untuk memeriksa cache dan mengukur deployment nyata.
    def __init__(self, source, head):
        super().__init__()
        self.source = source
        self.head = head

    # Mengambil fitur terakhir dari prompt baru, lalu memakai head yang dilatih dari cache.
    def forward(self, **batch):
        result = self.source(**batch, return_diagnostics=True)
        return self.head(result.diagnostics["features"], batch["candidate_mask"])


# Mengukur prompt baru termasuk tokenisasi dan transfer; tidak memakai lookup cache sebagai inferensi.
def profile_inputs(model, make_batch, rows, *, device="cpu", warmup=5, repeats=20):
    if len(rows) < 1 or warmup < 1 or repeats < 1:
        raise ValueError("profiling requires nonempty input and positive repetitions")
    model.eval()
    timings = []
    outputs = []
    with torch.no_grad():
        for index in range(warmup + repeats):
            row = rows[index % len(rows)]
            started = time.perf_counter()
            batch = make_batch([row])
            tokenized = time.perf_counter()
            batch = {key: value.to(device) for key, value in batch.items()}
            if device == "cuda":
                torch.cuda.synchronize()
            moved = time.perf_counter()
            result = model(**batch)
            if device == "cuda":
                torch.cuda.synchronize()
            ended = time.perf_counter()
            if index >= warmup:
                timings.append(
                    dict(
                        tokenization_seconds=tokenized - started,
                        transfer_seconds=moved - tokenized,
                        forward_seconds=ended - moved,
                        total_seconds=ended - started,
                        tokens=int(batch["attention_mask"].sum()),
                    )
                )
                outputs.append(
                    dict(
                        id=row["id"],
                        logits=result.logits[0, batch["candidate_mask"][0]]
                        .float()
                        .cpu()
                        .tolist(),
                    )
                )
    totals = torch.tensor(
        [row["total_seconds"] for row in timings], dtype=torch.float64
    )
    return dict(
        warmup=warmup,
        repeats=repeats,
        batch_size=1,
        device=device,
        median_seconds=float(totals.median()),
        p95_seconds=float(torch.quantile(totals, 0.95)),
        timings=timings,
        outputs=outputs,
        memory=memory_report(),
        note="Real input prompts; excludes source loading. Frozen-head deployment wrapper also computes the original scorer before applying its head; this overhead is included.",
    )
