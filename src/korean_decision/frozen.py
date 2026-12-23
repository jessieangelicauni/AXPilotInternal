"""Head-only diagnostics on one immutable cache from a shared baseline."""

from dataclasses import asdict
import math
import os
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as functions
from .config import ModelConfig
from .controls import SimpleAdapter, LoReFTControl, LinearClassifier
from .feature_update import GatedAdapter
from .files import replace_file
from .model import DecisionOutput, decision_loss
from .records import manifest
from .training import atomic_json, cpu_tree
from .validation import finite, masked_softmax


# Menyimpan tensor melalui file sementara agar cache dan checkpoint tidak tertulis sebagian.
def save_tensors(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    replace_file(temporary, path)


# Membuat fitur biasa tanpa autograd dari satu baseline yang seluruh bobotnya dibekukan.
def extract_features(model, make_batch, partitions, source_sha, batch_size=4):
    if model.variant != "baseline":
        raise ValueError("the shared source must be the baseline")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("cache batch size must be positive")
    if set(partitions) != {"train", "selection"}:
        raise ValueError("only train and selection may be cached")
    if not isinstance(source_sha, str) or len(source_sha) != 64:
        raise ValueError("source checksum must have 64 characters")
    data = manifest(partitions)
    model.eval()
    model.requires_grad_(False)
    source_rows = partitions["train"] + partitions["selection"]
    largest = max(source_rows, key=lambda row: len(row["options"]))
    sample = make_batch([largest])
    label_ids = sample["label_ids"]
    with torch.no_grad():
        answer_weights = (
            model.encoder.backbone.get_input_embeddings()
            .weight.index_select(0, label_ids)
            .float()
            .cpu()
            .clone()
        )
    cache = dict(
        format_version=1,
        source_checkpoint_sha256=source_sha,
        model_config=asdict(model.config),
        data=data,
        answer_weights=answer_weights,
        label_ids=label_ids.cpu().clone(),
        partitions={},
        max_replay_error=0.0,
    )
    captured = {}

    # Menyimpan output encoder dari forward lengkap untuk memeriksa replay cache secara independen.
    def capture(module, inputs, output):
        captured["tokens"] = output.detach()

    handle = model.encoder.register_forward_hook(capture)
    try:
        for split, rows in partitions.items():
            entries = []
            with torch.no_grad():
                for start in range(0, len(rows), batch_size):
                    examples = rows[start : start + batch_size]
                    batch = make_batch(examples)
                    if not torch.equal(
                        batch["label_ids"], label_ids[: len(batch["label_ids"])]
                    ):
                        raise ValueError("answer labels differ between batches")
                    reference = model(**batch)
                    hidden = captured["tokens"].float()
                    for index, row in enumerate(examples):
                        valid = batch["attention_mask"][index]
                        tokens = hidden[index, valid].detach().cpu().clone()
                        segments = (
                            batch["segment_ids"][index, valid].detach().cpu().clone()
                        )
                        count = len(row["options"])
                        replay = functions.linear(tokens[-1], answer_weights[:count])
                        direct = reference.logits[index, :count]
                        torch.testing.assert_close(replay, direct, atol=1e-5, rtol=1e-5)
                        cache["max_replay_error"] = max(
                            cache["max_replay_error"],
                            float((replay - direct).abs().max()),
                        )
                        entries.append(
                            dict(
                                id=row["id"],
                                group_id=row["group_id"],
                                target=row["target"],
                                answer_count=count,
                                tokens=tokens,
                                segments=segments,
                            )
                        )
            cache["partitions"][split] = entries
    finally:
        handle.remove()
    if any(
        value.requires_grad or value.grad is not None for value in model.parameters()
    ):
        raise RuntimeError("source weights were not completely frozen")
    validate_cache(cache, source_sha)
    return cache


# Memeriksa identitas sumber, ukuran tensor, label, dan pemisahan data cache.
def validate_cache(cache, expected_sha):
    if (
        cache.get("format_version") != 1
        or cache.get("source_checkpoint_sha256") != expected_sha
    ):
        raise ValueError("cache source or format differs")
    if set(cache.get("partitions", {})) != {"train", "selection"}:
        raise ValueError("invalid cached partitions")
    config = ModelConfig(**cache["model_config"])
    weights = cache["answer_weights"]
    if (
        not isinstance(weights, torch.Tensor)
        or weights.ndim != 2
        or weights.shape[1] != config.hidden_size
        or weights.shape[0] < 2
        or weights.dtype != torch.float32
    ):
        raise ValueError("invalid cached answer weights")
    if weights.requires_grad or weights.device.type != "cpu":
        raise ValueError("cached readout must be frozen on CPU")
    finite(weights, "cached answer weights")
    previous_ids, previous_groups = set(), set()
    for split, entries in cache["partitions"].items():
        if not entries or len(entries) != cache["data"][split]["count"]:
            raise ValueError("cache record count differs")
        ids, groups = set(), set()
        for entry in entries:
            if entry["id"] in ids:
                raise ValueError("duplicate cached ID")
            ids.add(entry["id"])
            groups.add(entry["group_id"])
            tokens, segments = entry["tokens"], entry["segments"]
            if (
                not isinstance(tokens, torch.Tensor)
                or tokens.ndim != 2
                or tokens.shape[0] < 1
                or tokens.shape[1] != config.hidden_size
                or tokens.dtype != torch.float32
            ):
                raise ValueError("invalid cached token features")
            if (
                not isinstance(segments, torch.Tensor)
                or segments.shape != tokens.shape[:1]
                or segments.dtype != torch.long
            ):
                raise ValueError("invalid cached segments")
            if (
                tokens.requires_grad
                or tokens.device.type != "cpu"
                or segments.device.type != "cpu"
            ):
                raise ValueError("features must be detached CPU tensors")
            if (segments < 0).any() or not (segments > 0).any():
                raise ValueError("cached content segments are missing")
            finite(tokens, "cached token features")
            if (
                type(entry["answer_count"]) is not int
                or not 2 <= entry["answer_count"] <= weights.shape[0]
            ):
                raise ValueError("invalid cached answer count")
            if (
                type(entry["target"]) is not int
                or not 0 <= entry["target"] < entry["answer_count"]
            ):
                raise ValueError("invalid cached target")
        if ids != set(cache["data"][split]["ids"]) or groups != set(
            cache["data"][split]["groups"]
        ):
            raise ValueError("cached record identity differs")
        if ids & previous_ids or groups & previous_groups:
            raise ValueError("cached split leakage")
        previous_ids.update(ids)
        previous_groups.update(groups)
    return config


# Memuat cache tepercaya dengan deserialisasi terbatas dan memeriksa sumbernya.
def load_features(path, expected_sha):
    cache = torch.load(path, map_location="cpu", weights_only=True)
    validate_cache(cache, expected_sha)
    return cache


# Menyatukan fitur panjang berbeda tanpa mengubah tensor cache aslinya.
def feature_batch(entries, answer_count):
    tokens = nn.utils.rnn.pad_sequence(
        [entry["tokens"] for entry in entries], batch_first=True
    )
    segments = nn.utils.rnn.pad_sequence(
        [entry["segments"] for entry in entries], batch_first=True
    )
    lengths = torch.tensor([len(entry["tokens"]) for entry in entries])
    mask = torch.arange(tokens.shape[1])[None] < lengths[:, None]
    decisions = torch.stack([entry["tokens"][-1] for entry in entries]).unsqueeze(1)
    candidates = (
        torch.arange(answer_count)[None]
        < torch.tensor([entry["answer_count"] for entry in entries])[:, None]
    )
    targets = torch.tensor([entry["target"] for entry in entries])
    return dict(
        features=decisions,
        tokens=tokens,
        mask=mask,
        segments=segments,
        candidates=candidates,
        targets=targets,
    )


# Menghasilkan skor memakai head baru dan readout beku yang sama untuk semua varian.
def frozen_forward(head, batch, weights):
    features = batch["features"]
    if isinstance(head, LinearClassifier):
        logits = head(features)
    else:
        if head is not None:
            features = head(
                features, batch["tokens"], batch["mask"], batch["segments"]
            ).features
        logits = functions.linear(features[:, 0], weights)
    logits = logits.masked_fill(~batch["candidates"], 0)
    finite(logits, "frozen-feature logits")
    probabilities = masked_softmax(logits, batch["candidates"])
    return DecisionOutput(
        logits, probabilities, batch["candidates"], probabilities.argmax(-1), None
    )


# Membuat head yang sama seperti eksperimen utama tanpa memuat backbone baru.
def make_head(config, variant, rank, answer_weights=None):
    if type(rank) is not int or not 1 <= rank <= config.hidden_size // 2:
        raise ValueError("invalid frozen head rank")
    if variant == "linear":
        return LinearClassifier(config, answer_weights)
    if variant == "baseline":
        return None
    if variant in ("local", "past", "future"):
        return GatedAdapter(config, rank, variant)
    if variant == "adapter":
        return SimpleAdapter(config, 2 * rank)
    if variant == "loreft":
        return LoReFTControl(config, 2 * rank)
    raise ValueError("unknown frozen head variant")


# Menilai fitur yang sama tanpa mengubah head atau memakai data test.
def evaluate_head(head, entries, weights, batch_size=8):
    from .evaluation import metrics

    if head is not None:
        head.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(entries), batch_size):
            selected = entries[start : start + batch_size]
            batch = feature_batch(selected, len(weights))
            output = frozen_forward(head, batch, weights)
            for index, entry in enumerate(selected):
                predictions.append(
                    dict(
                        id=entry["id"],
                        group_id=entry["group_id"],
                        target=entry["target"],
                        prediction=int(output.decision_indices[index]),
                        logits=output.logits[index, : entry["answer_count"]].tolist(),
                    )
                )
    scores = metrics(
        [row["logits"] for row in predictions], [row["target"] for row in predictions]
    )
    return scores, predictions


# Melatih hanya head selama anggaran tetap dan menyimpan hasil terbaik serta epoch terakhir.
def fit_head(
    cache,
    config,
    variant,
    folder,
    *,
    rank=8,
    seed=42,
    epochs=20,
    learning_rate=0.001,
    batch_size=8,
):
    if (
        type(epochs) is not int
        or epochs < 1
        or type(batch_size) is not int
        or batch_size < 1
    ):
        raise ValueError("invalid head training budget")
    if (
        type(seed) is not int
        or seed < 0
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("invalid head seed or learning rate")
    validate_cache(cache, cache["source_checkpoint_sha256"])
    torch.manual_seed(seed)
    head = make_head(config, variant, rank, cache["answer_weights"])
    if head is None:
        raise ValueError("the baseline has no trainable head")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=learning_rate, weight_decay=0.01
    )
    train = cache["partitions"]["train"]
    selection = cache["partitions"]["selection"]
    weights = cache["answer_weights"]
    initial, initial_predictions = evaluate_head(head, selection, weights, batch_size)
    baseline, _ = evaluate_head(None, selection, weights, batch_size)
    for key in ["accuracy", "nll", "brier"]:
        if abs(initial[key] - baseline[key]) > 1e-5:
            raise ValueError("head does not start at the shared baseline")
    initial_state = cpu_tree(head.state_dict())
    best, best_epoch, best_state = initial, 0, initial_state
    history = [dict(epoch=0, selection=initial)]
    protocol = dict(
        rank=rank,
        seed=seed,
        epochs=epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        source_checkpoint_sha256=cache["source_checkpoint_sha256"],
        cache_sha256=cache.get("cache_file_sha256"),
        source_data=cache["data"],
    )
    save_tensors(
        folder / "best.pt",
        dict(
            format_version=1,
            variant=variant,
            protocol=protocol,
            epoch=0,
            model=best_state,
        ),
    )
    atomic_json(folder / "initial_selection.json", initial_predictions)
    steps = 0
    for epoch in range(1, epochs + 1):
        head.train()
        order = torch.randperm(
            len(train), generator=torch.Generator().manual_seed(seed + epoch)
        ).tolist()
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            examples = [train[index] for index in order[start : start + batch_size]]
            batch = feature_batch(examples, len(weights))
            optimizer.zero_grad(set_to_none=True)
            loss = decision_loss(frozen_forward(head, batch, weights), batch["targets"])
            loss.backward()
            for name, value in head.named_parameters():
                if value.grad is None or not torch.isfinite(value.grad).all():
                    raise FloatingPointError("invalid head gradient: " + name)
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total_loss += float(loss.detach()) * len(examples)
        scores, last_predictions = evaluate_head(head, selection, weights, batch_size)
        history.append(
            dict(epoch=epoch, train_nll=total_loss / len(train), selection=scores)
        )
        if scores["nll"] < best["nll"]:
            best, best_epoch, best_state = scores, epoch, cpu_tree(head.state_dict())
            save_tensors(
                folder / "best.pt",
                dict(
                    format_version=1,
                    variant=variant,
                    protocol=protocol,
                    epoch=epoch,
                    model=best_state,
                ),
            )
        save_tensors(
            folder / "last.pt",
            dict(
                format_version=1,
                variant=variant,
                protocol=protocol,
                epoch=epoch,
                model=cpu_tree(head.state_dict()),
                optimizer=cpu_tree(optimizer.state_dict()),
            ),
        )
        atomic_json(folder / "history.json", history)
        if epoch % 5 == 0 or epoch == epochs:
            print(
                f'{variant}: epoch {epoch}/{epochs}; selection accuracy {scores["accuracy"]:.4f}, NLL {scores["nll"]:.4f}',
                flush=True,
            )
    last = scores
    atomic_json(folder / "last_selection.json", last_predictions)
    saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    if (
        saved["variant"] != variant
        or saved["protocol"] != protocol
        or saved["epoch"] != best_epoch
    ):
        raise ValueError("saved head provenance differs")
    head.load_state_dict(saved["model"], strict=True)
    restored, best_predictions = evaluate_head(head, selection, weights, batch_size)
    if abs(restored["nll"] - best["nll"]) > 1e-7:
        raise RuntimeError("best head checkpoint replay differs")
    atomic_json(folder / "best_selection.json", best_predictions)
    result = dict(
        status="completed",
        variant=variant,
        initial=initial,
        best=best,
        best_epoch=best_epoch,
        last=last,
        optimizer_steps=steps,
        trainable_parameters=sum(p.numel() for p in head.parameters()),
        protocol=protocol,
        test_evaluated=False,
        cache_only_training=True,
    )
    atomic_json(folder / "report.json", result)
    return result
