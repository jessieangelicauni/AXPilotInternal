"""Repeat the head-only diagnostic across matched head-training seeds."""

import argparse
import json
from pathlib import Path
import statistics
import torch
from korean_decision.frozen import load_features, validate_cache, fit_head
from korean_decision.training import atomic_json
from run_frozen_heads import file_checksum


# Mengulang seed head pada cache yang sama tanpa memuat atau melatih ulang Qwen.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", default="runs/frozen_sentineg_heads")
    parser.add_argument("--output", default="runs/frozen_sentineg_repeats")
    arguments = parser.parse_args()
    source = Path(arguments.source_run)
    report = json.loads((source / "report.json").read_text(encoding="utf-8"))
    if report["status"] != "completed" or not report["source_and_cache_unchanged"]:
        raise ValueError("the verified single-seed experiment must finish first")
    cache_path = source / "features.pt"
    if file_checksum(cache_path) != report["shared_cache_sha256"]:
        raise ValueError("source cache changed")
    output = Path(arguments.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("use a new repeated-head directory")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    cache = load_features(cache_path, report["shared_checkpoint_sha256"])
    cache["cache_file_sha256"] = report["shared_cache_sha256"]
    config = validate_cache(cache, report["shared_checkpoint_sha256"])
    variants = ["adapter", "local", "past", "future", "loreft"]
    initial_seed = report["seed"]
    seeds = [initial_seed + i for i in range(5)]
    results = {str(initial_seed): report["heads"]}
    result = dict(
        status="running",
        shared_backbone_checkpoints=1,
        head_training_seeds=seeds,
        source_checkpoint_sha256=report["shared_checkpoint_sha256"],
        cache_sha256=report["shared_cache_sha256"],
        baseline=report["baseline"],
        test_evaluated=False,
        calibration_used=False,
        results=results,
        limitation="Head initialization and minibatch-order variation only. Same small selection split, one backbone checkpoint, and selection-NLL checkpointing. No independent test or pipeline-seed significance claim.",
    )
    atomic_json(output / "report.json", result)
    for seed in seeds[1:]:
        print(
            f"Starting frozen head seed {seed}; Qwen and LoRA remain fixed.", flush=True
        )
        results[str(seed)] = {}
        for variant in variants:
            row = fit_head(
                cache,
                config,
                variant,
                output / f"seed_{seed}" / variant,
                rank=report["heads"][variant]["protocol"]["rank"],
                seed=seed,
                epochs=report["epochs_per_head"],
                learning_rate=report["head_learning_rate"],
                batch_size=report["batch_size"],
            )
            results[str(seed)][variant] = row
            atomic_json(output / "report.json", result)
    summary = {}
    for variant in variants:
        values = [results[str(seed)][variant] for seed in seeds]
        best_accuracy = [row["best"]["accuracy"] for row in values]
        best_nll = [row["best"]["nll"] for row in values]
        last_accuracy = [row["last"]["accuracy"] for row in values]
        summary[variant] = dict(
            best_selection_accuracy_mean=statistics.mean(best_accuracy),
            best_selection_accuracy_sd=statistics.stdev(best_accuracy),
            best_selection_nll_mean=statistics.mean(best_nll),
            best_selection_nll_sd=statistics.stdev(best_nll),
            last_selection_accuracy_mean=statistics.mean(last_accuracy),
            best_epochs=[row["best_epoch"] for row in values],
        )
    differences = [
        results[str(seed)]["future"]["best"]["accuracy"]
        - results[str(seed)]["past"]["best"]["accuracy"]
        for seed in seeds
    ]
    result.update(
        status="completed",
        summary=summary,
        future_minus_past_accuracy_by_head_seed=differences,
        future_minus_past_mean=statistics.mean(differences),
        cache_unchanged=file_checksum(cache_path) == report["shared_cache_sha256"],
    )
    if not result["cache_unchanged"]:
        raise RuntimeError("shared cache was changed")
    atomic_json(output / "report.json", result)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
