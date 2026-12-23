"""Export measured results only after the full study has actually completed."""

import argparse
import csv
import json
from pathlib import Path
import statistics


# Membuat tabel kualitas dan biaya dari hasil final, serta menolak laporan yang belum selesai.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/full_efficiency_cpu")
    arguments = parser.parse_args()
    root = Path(arguments.run_dir)
    status = json.loads((root / "status.json").read_text())
    if status["status"] != "comparison_completed_on_selected_device":
        raise RuntimeError(
            "full study has not completed; use scripts/study_status.py for progress"
        )
    results = json.loads((root / "final_results.json").read_text())
    choices = json.loads((root / "selected_models.json").read_text())["choices"]
    rows = []
    for dataset, methods in results.items():
        index = json.loads((root / dataset / "fit_cache/index.json").read_text())
        cache_seconds = sum(
            index[key]
            for key in [
                "model_load_seconds",
                "tokenization_seconds",
                "forward_seconds",
                "serialization_seconds",
            ]
        )
        for method, items in methods.items():
            accuracies = [item["test"]["raw"]["accuracy"] for item in items]
            profile = [item["deployment_profile"]["median_seconds"] for item in items]
            selected_cost = []
            tuning_cost = 0.0
            if method != "readout":
                chosen = choices[dataset][method]
                selected_cost = [
                    r["total_recorded_session_seconds"] for r in chosen["runs"]
                ]
                tuning_cost = sum(
                    r["total_recorded_session_seconds"] for r in chosen["tuning_trials"]
                )
            row = dict(
                dataset=dataset,
                method=method,
                runs=len(items),
                test_accuracy_mean=statistics.mean(accuracies),
                test_accuracy_sd=(
                    statistics.stdev(accuracies) if len(items) > 1 else None
                ),
                test_macro_f1_mean=statistics.mean(
                    item["test"]["raw"]["macro_f1"] for item in items
                ),
                test_nll_mean=statistics.mean(
                    item["test"]["raw"]["nll"] for item in items
                ),
                calibrated_test_nll_mean=statistics.mean(
                    item["test"]["calibrated"]["nll"] for item in items
                ),
                calibrated_test_ece_mean=statistics.mean(
                    item["test"]["calibrated"]["ece"] for item in items
                ),
                fit_cache_bytes=index["cache_bytes"] if method != "lora" else 0,
                measured_fit_cache_phase_seconds=(
                    cache_seconds if method != "lora" else 0
                ),
                mean_selected_training_session_seconds=(
                    statistics.mean(selected_cost) if selected_cost else 0
                ),
                tuning_training_session_seconds=tuning_cost,
                full_input_median_latency_mean_seconds=statistics.mean(profile),
            )
            rows.append(row)
    with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Completed full-data comparison",
        "",
        "Raw independent-test metrics; calibrated metrics are separately labelled. No GPU claim follows from a CPU run.",
        "",
        "| Dataset | Method | Runs | Accuracy mean (%) | SD (pp) | Macro-F1 | Calibrated NLL |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        sd = (
            f"{100*row['test_accuracy_sd']:.2f}"
            if row["test_accuracy_sd"] is not None
            else "n/a"
        )
        lines.append(
            f"| {row['dataset']} | {row['method']} | {row['runs']} | {100*row['test_accuracy_mean']:.2f} | {sd} | {row['test_macro_f1_mean']:.4f} | {row['calibrated_test_nll_mean']:.4f} |"
        )
    lines += [
        "",
        "Fit-cache phase seconds are measured subtotals, not total end-to-end wall time: validation, chunk hashing/reload and orchestration overhead are outside those phase clocks. Tuning cost and cache reuse must not be omitted or double-counted. Interrupted hard-kill work may not have a closed timing record.",
        "",
        "Full-input latency includes tokenization, transfers and model forward, excluding model loading. Memory reports are process-lifetime peaks where supported, not isolated per-phase CPU peaks. Seed 42 selected the learning rate; report seeds 43–46 separately as well.",
    ]
    (root / "COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote comparison.csv and COMPARISON.md from completed actual runs.")


if __name__ == "__main__":
    main()
