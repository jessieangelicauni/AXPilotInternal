"""Summarize the shared-backbone diagnostic without treating selection as test."""

import argparse
import csv
import json
from pathlib import Path


# Membuat tabel dari hasil yang tersimpan tanpa menjalankan atau mengubah model.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="runs/frozen_sentineg_repeats")
    arguments = parser.parse_args()
    folder = Path(arguments.run)
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if report["status"] != "completed" or not report["cache_unchanged"]:
        raise ValueError("a completed, unchanged-cache experiment is required")
    rows = []
    for seed in report["head_training_seeds"]:
        for variant, result in report["results"][str(seed)].items():
            rows.append(
                dict(
                    seed=seed,
                    variant=variant,
                    best_epoch=result["best_epoch"],
                    best_accuracy=result["best"]["accuracy"],
                    best_nll=result["best"]["nll"],
                    last_accuracy=result["last"]["accuracy"],
                    last_nll=result["last"]["nll"],
                )
            )
    with (folder / "per_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Shared frozen-backbone diagnostic",
        "",
        "One fixed Qwen+LoRA checkpoint; five head-training seeds; 64 train and 64 selection examples.",
        "Best means minimum selection NLL. Accuracy is selection-only; SD is across head seeds, not a confidence interval.",
        "",
        "| Head | Best accuracy mean +/- SD (%) | Best NLL mean | Last accuracy mean (%) |",
        "|---|---:|---:|---:|",
    ]
    summary_rows = []
    for variant, values in report["summary"].items():
        row = dict(variant=variant, **values)
        summary_rows.append(
            {key: value for key, value in row.items() if key != "best_epochs"}
        )
        lines.append(
            f"| {variant} | {100 * values['best_selection_accuracy_mean']:.2f} +/- {100 * values['best_selection_accuracy_sd']:.2f} | {values['best_selection_nll_mean']:.6f} | {100 * values['last_selection_accuracy_mean']:.2f} |"
        )
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    values = report["summary"]
    best_difference = 100 * (
        values["future"]["best_selection_accuracy_mean"]
        - values["past"]["best_selection_accuracy_mean"]
    )
    last_difference = 100 * (
        values["future"]["last_selection_accuracy_mean"]
        - values["past"]["last_selection_accuracy_mean"]
    )
    lines.extend(
        [
            "",
            f"Future minus past at best checkpoints: {best_difference:+.3f} percentage points; at last checkpoints: {last_difference:+.3f} percentage points.",
            "No independent test, calibration, significance, GPU-fit, or novelty claim follows from this diagnostic.",
            "The original joint-training pilot has a different update budget and learning rate, so it is not a controlled freezing-versus-joint comparison.",
            "",
            f"Source checkpoint SHA256: {report['source_checkpoint_sha256']}",
            f"Feature cache SHA256: {report['cache_sha256']}",
        ]
    )
    (folder / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote SUMMARY.md, summary.csv, and per_seed.csv")


if __name__ == "__main__":
    main()
