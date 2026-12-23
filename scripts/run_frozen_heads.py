"""Train fresh heads on cached features from one frozen baseline and LoRA."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time
import torch
from korean_decision.frozen import (
    extract_features,
    save_tensors,
    load_features,
    validate_cache,
    evaluate_head,
    fit_head,
)
from korean_decision.records import read_records, manifest
from korean_decision.runner import construct
from korean_decision.training import load_checkpoint, load_model_weights, atomic_json


# Membuat identitas berkas agar cache dan semua checkpoint head memakai sumber yang sama.
def file_checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# Mengekstrak sekali lalu melatih hanya head pada fitur train dan selection yang tetap.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-dir", default="runs/cpu_sentineg_pilot")
    parser.add_argument("--output", default="runs/frozen_sentineg_heads")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--head-rank", type=int, default=8)
    arguments = parser.parse_args()
    if arguments.threads < 1:
        parser.error("threads must be positive")
    output = Path(arguments.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("use a new frozen-head output directory")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(arguments.threads)
    pilot = Path(arguments.pilot_dir)
    source = pilot / "baseline/best.pt"
    source_sha = file_checksum(source)
    checkpoint = load_checkpoint(source)
    spec = checkpoint["experiment"]["spec"]
    if (
        spec["model"]["variant"] != "baseline"
        or spec["model"]["load_dtype"] != "float32"
    ):
        raise ValueError("this diagnostic expects the FP32 CPU baseline checkpoint")
    partitions = {
        split: read_records(pilot / f"{split}.jsonl", split=split)
        for split in ["train", "selection"]
    }
    if manifest(partitions) != checkpoint["data"]:
        raise ValueError("pilot data does not match the shared baseline")
    print("Loading one shared baseline; backbone and LoRA will be frozen.", flush=True)
    model, make_batch, _ = construct(spec, local_files_only=True)
    load_model_weights(model, checkpoint)
    started = time.perf_counter()
    cache = extract_features(model, make_batch, partitions, source_sha, batch_size=4)
    for key, value in checkpoint["model"].items():
        if not torch.equal(value, model.state_dict()[key].cpu()):
            raise RuntimeError("shared source weights changed during caching")
    cache_path = output / "features.pt"
    save_tensors(cache_path, cache)
    del model, make_batch, cache
    gc.collect()
    if file_checksum(source) != source_sha:
        raise RuntimeError("source checkpoint changed")
    cache = load_features(cache_path, source_sha)
    cache["cache_file_sha256"] = file_checksum(cache_path)
    config = validate_cache(cache, source_sha)
    baseline, baseline_predictions = evaluate_head(
        None,
        cache["partitions"]["selection"],
        cache["answer_weights"],
        arguments.batch_size,
    )
    original = json.loads((pilot / "pilot_report.json").read_text(encoding="utf-8"))[
        "variants"
    ]["baseline"]["trained"]
    if (
        baseline["accuracy"] != original["accuracy"]
        or abs(baseline["nll"] - original["nll"]) > 1e-5
    ):
        raise ValueError("cached baseline scores differ from the pilot")
    report = dict(
        status="running",
        diagnostic_only=True,
        test_evaluated=False,
        calibration_used=False,
        frozen_backbone=True,
        frozen_lora=True,
        shared_checkpoint_sha256=source_sha,
        shared_cache_sha256=cache["cache_file_sha256"],
        data=cache["data"],
        cache_seconds=time.perf_counter() - started,
        cache_bytes=cache_path.stat().st_size,
        max_replay_error=cache["max_replay_error"],
        seed=arguments.seed,
        epochs_per_head=arguments.epochs,
        head_learning_rate=arguments.learning_rate,
        batch_size=arguments.batch_size,
        baseline=baseline,
        heads={},
        limitation="One shared baseline fitted on the pilot train split; one head seed and a small repeatedly inspected selection split. Best-checkpoint selection is optimistic and is not a test result.",
    )
    atomic_json(output / "baseline_selection.json", baseline_predictions)
    atomic_json(output / "report.json", report)
    print(
        f'Feature cache verified: {cache_path.stat().st_size/1024**2:.1f} MiB; baseline accuracy {baseline["accuracy"]:.4f}',
        flush=True,
    )
    for variant in ["adapter", "local", "past", "future", "loreft"]:
        print("Training fresh frozen-backbone head: " + variant, flush=True)
        result = fit_head(
            cache,
            config,
            variant,
            output / variant,
            rank=arguments.head_rank,
            seed=arguments.seed,
            epochs=arguments.epochs,
            learning_rate=arguments.learning_rate,
            batch_size=arguments.batch_size,
        )
        if result["protocol"]["cache_sha256"] != report["shared_cache_sha256"]:
            raise RuntimeError("head used a different feature cache")
        report["heads"][variant] = result
        atomic_json(output / "report.json", report)
    if file_checksum(cache_path) != report["shared_cache_sha256"]:
        raise RuntimeError("frozen cache was modified")
    if file_checksum(source) != source_sha:
        raise RuntimeError("source baseline was modified")
    report["status"] = "completed"
    report["source_and_cache_unchanged"] = True
    atomic_json(output / "report.json", report)
    print(
        "Frozen-head diagnostic completed without changing the source or evaluating test.",
        flush=True,
    )


if __name__ == "__main__":
    main()
