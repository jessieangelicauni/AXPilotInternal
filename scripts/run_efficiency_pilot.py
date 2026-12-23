"""Small train/selection diagnostic from original Qwen weights, without LoRA."""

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
from korean_decision.lora import LoRALinear
from korean_decision.pilot import choose_groups
from korean_decision.prompts import tokenize_choices
from korean_decision.qwen import load_qwen3, QwenDecisionModel
from korean_decision.records import read_records
from korean_decision.training import atomic_json


# Memastikan setiap head memakai cache yang sama melalui identitas isi file.
def file_checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# Menguji head sederhana dari Qwen asli tanpa mengambil checkpoint LoRA pilot lama.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/kobest_sentineg")
    parser.add_argument("--output", default="runs/efficiency_original_qwen")
    parser.add_argument("--train-limit", type=int, default=64)
    parser.add_argument("--selection-limit", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    arguments = parser.parse_args()
    if (
        min(
            arguments.train_limit,
            arguments.selection_limit,
            arguments.epochs,
            arguments.threads,
        )
        < 1
    ):
        parser.error("budgets must be positive")
    output = Path(arguments.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(arguments.threads)
    partitions = {
        split: choose_groups(
            read_records(Path(arguments.data_dir) / f"{split}.jsonl", split=split),
            limit,
            seed,
        )
        for split, limit, seed in [
            ("train", arguments.train_limit, arguments.seed),
            ("selection", arguments.selection_limit, arguments.seed + 1),
        ]
    }
    for split, rows in partitions.items():
        (output / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
    started = time.perf_counter()
    encoder, tokenizer = load_qwen3(
        local_files_only=True, load_dtype="float32", gradient_checkpointing=False
    )
    model = QwenDecisionModel(encoder, variant="baseline", lora_rank=0)
    if any(isinstance(module, LoRALinear) for module in model.modules()):
        raise RuntimeError("original-Qwen route must contain no LoRA")
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("source parameters must all be frozen")
    source = dict(
        kind="pinned_original_pretrained_no_lora",
        provenance=encoder.provenance,
        total_parameters=sum(p.numel() for p in model.parameters()),
        trainable_source_parameters=0,
        lora_modules=0,
    )
    source_file = output / "source.json"
    atomic_json(source_file, source)
    source_sha = file_checksum(source_file)
    loaded = time.perf_counter()

    # Menyiapkan prompt yang sama tanpa membaca target ketika melakukan encoding.
    def make_batch(rows):
        return tokenize_choices(
            tokenizer,
            [row["state"] for row in rows],
            [row["question"] for row in rows],
            [row["options"] for row in rows],
            max_length=model.config.max_length,
        )

    versions = {name: p._version for name, p in model.named_parameters()}
    cache = extract_features(model, make_batch, partitions, source_sha, batch_size=4)
    if versions != {name: p._version for name, p in model.named_parameters()}:
        raise RuntimeError("source tensor changed during feature extraction")
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError("source gradients must remain absent")
    cache["source_kind"] = source["kind"]
    cache["source_identity_note"] = (
        "source_checkpoint_sha256 identifies source.json metadata, not a fitted LoRA checkpoint or raw model-weight checksum"
    )
    cache_file = output / "features.pt"
    save_tensors(cache_file, cache)
    del model, encoder, tokenizer, make_batch, cache
    gc.collect()
    cached = time.perf_counter()
    cache = load_features(cache_file, source_sha)
    cache_sha = file_checksum(cache_file)
    cache["cache_file_sha256"] = cache_sha
    config = validate_cache(cache, source_sha)
    baseline, predictions = evaluate_head(
        None, cache["partitions"]["selection"], cache["answer_weights"], 8
    )
    atomic_json(output / "baseline_selection.json", predictions)
    report = dict(
        status="running",
        diagnostic_only=True,
        source=source,
        source_manifest_sha256=source_sha,
        cache_sha256=cache_sha,
        source_load_seconds=loaded - started,
        extraction_and_cache_seconds=cached - loaded,
        cache_bytes=cache_file.stat().st_size,
        data=cache["data"],
        seed=arguments.seed,
        baseline=baseline,
        heads={},
        test_evaluated=False,
        calibration_used=False,
        cpu_only=True,
        gpu_memory_measured=False,
        source_identity_note=cache["source_identity_note"],
        limitation="Selection-only pilot. Timings include checkpoint selection and saving; phase subtotals exclude preparation, cache reload and baseline evaluation. No controlled LoRA timing comparison or GPU measurement.",
    )
    atomic_json(output / "report.json", report)
    for variant in ["linear", "adapter", "loreft"]:
        started_head = time.perf_counter()
        result = fit_head(
            cache,
            config,
            variant,
            output / variant,
            rank=8,
            seed=arguments.seed,
            epochs=arguments.epochs,
            batch_size=8,
            learning_rate=0.001,
        )
        result["head_fit_seconds"] = time.perf_counter() - started_head
        result["measured_phase_subtotal_seconds"] = (
            report["source_load_seconds"]
            + report["extraction_and_cache_seconds"]
            + result["head_fit_seconds"]
        )
        report["heads"][variant] = result
        atomic_json(output / variant / "report.json", result)
        atomic_json(output / "report.json", report)
    if (
        file_checksum(cache_file) != cache_sha
        or file_checksum(source_file) != source_sha
    ):
        raise RuntimeError("source manifest or cache changed")
    report.update(status="completed", source_manifest_and_cache_unchanged=True)
    atomic_json(output / "report.json", report)
    print(
        json.dumps(
            {
                name: dict(
                    accuracy=row["best"]["accuracy"],
                    nll=row["best"]["nll"],
                    head_parameters=row["trainable_parameters"],
                    head_fit_seconds=row["head_fit_seconds"],
                )
                for name, row in report["heads"].items()
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
