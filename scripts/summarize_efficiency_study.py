"""Export tables and learning curves from completed frozen-feature experiments."""

import argparse
import csv
import json
from pathlib import Path
import statistics


# Menyusun tabel dari test final; tidak menebak hasil dari selection atau pilot.
def summarize(root, *, plots=True):
    root = Path(root)
    status = json.loads((root / "status.json").read_text())
    if status["status"] != "frozen_study_completed":
        raise RuntimeError("frozen study has not completed")
    protocol = json.loads((root / "protocol.json").read_text())
    results = json.loads((root / "final_results.json").read_text())
    choices = json.loads((root / "selected_models.json").read_text())["choices"]
    rows = []
    for dataset, methods in results.items():
        cache = json.loads((root / dataset / "fit_cache/index.json").read_text())
        for method, items in methods.items():
            fractions = (
                [None] if method == "readout" else protocol["settings"]["fractions"]
            )
            for fraction in fractions:
                selected = [row for row in items if row["fraction"] == fraction]
                accuracies = [row["test"]["raw"]["accuracy"] for row in selected]
                expected = (
                    1 if method == "readout" else len(protocol["settings"]["seeds"])
                )
                if len(selected) != expected:
                    raise ValueError("missing final fraction or seed results")
                untuned = [
                    r for r in selected if r["seed"] != protocol["settings"]["seeds"][0]
                ]
                runs = (
                    []
                    if method == "readout"
                    else [
                        r
                        for r in choices[dataset][method]["runs"]
                        if r["fraction"] == fraction
                    ]
                )
                training = [r["fit_data"]["train"]["count"] for r in runs]
                row = dict(
                    dataset=dataset,
                    method=method,
                    nominal_training_fraction=fraction,
                    runs=len(selected),
                    actual_training_examples_mean=(
                        statistics.mean(training) if training else 0
                    ),
                    trainable_parameters=runs[0]["trainable_parameters"] if runs else 0,
                    backbone_trainable_parameters=0,
                    training_examples_min=min(training) if training else 0,
                    training_examples_max=max(training) if training else 0,
                    fixed_selection_examples=cache["source"]["data"]["selection"][
                        "count"
                    ],
                    fixed_calibration_examples=selected[0]["final_data"]["calibration"][
                        "count"
                    ],
                    accuracy_mean=statistics.mean(accuracies),
                    accuracy_mean_without_tuning_seed=(
                        statistics.mean(r["test"]["raw"]["accuracy"] for r in untuned)
                        if method != "readout"
                        else None
                    ),
                    calibrated_nll_mean_without_tuning_seed=(
                        statistics.mean(r["test"]["calibrated"]["nll"] for r in untuned)
                        if method != "readout"
                        else None
                    ),
                    raw_brier_mean=statistics.mean(
                        r["test"]["raw"]["brier"] for r in selected
                    ),
                    calibrated_brier_mean=statistics.mean(
                        r["test"]["calibrated"]["brier"] for r in selected
                    ),
                    raw_ece_mean=statistics.mean(
                        r["test"]["raw"]["ece"] for r in selected
                    ),
                    accuracy_sd=(
                        statistics.stdev(accuracies) if len(selected) > 1 else None
                    ),
                    macro_f1_mean=statistics.mean(
                        r["test"]["raw"]["macro_f1"] for r in selected
                    ),
                    raw_nll_mean=statistics.mean(
                        r["test"]["raw"]["nll"] for r in selected
                    ),
                    calibrated_nll_mean=statistics.mean(
                        r["test"]["calibrated"]["nll"] for r in selected
                    ),
                    calibrated_ece_mean=statistics.mean(
                        r["test"]["calibrated"]["ece"] for r in selected
                    ),
                    mean_head_training_session_seconds=(
                        statistics.mean(
                            r["total_recorded_session_seconds"] for r in runs
                        )
                        if runs
                        else 0
                    ),
                    shared_fit_cache_bytes=cache["cache_bytes"],
                    shared_fit_cache_phase_seconds=sum(
                        cache[key]
                        for key in [
                            "model_load_seconds",
                            "tokenization_seconds",
                            "forward_seconds",
                            "serialization_seconds",
                        ]
                    ),
                )
                rows.append(row)
    costs = {}
    for dataset in results:
        trial_files = list((root / dataset).glob("fraction_*/*/lr_*/outcome.json"))
        trials = [json.loads(path.read_text()) for path in trial_files]
        costs[dataset] = dict(
            unique_completed_head_trials=len(trials),
            all_head_trial_session_seconds=sum(
                row["total_recorded_session_seconds"] for row in trials
            ),
            note="Includes extra tuning trials and recorded failed/retried sessions; shared cache counted separately. Hard-killed work may lack a closed clock.",
        )
    (root / "costs.json").write_text(
        json.dumps(costs, indent=2) + "\n", encoding="utf-8"
    )
    with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Completed frozen-feature study",
        "",
        "Independent-test results. SD includes subset sampling, head initialization and batch order. It is not a confidence interval.",
        "",
        "| Dataset | Head | Train fraction | Accuracy mean (%) | SD (pp) | Calibrated NLL |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        fraction = (
            "n/a"
            if row["nominal_training_fraction"] is None
            else f"{100*row['nominal_training_fraction']:.0f}%"
        )
        sd = "n/a" if row["accuracy_sd"] is None else f"{100*row['accuracy_sd']:.2f}"
        lines.append(
            f"| {row['dataset']} | {row['method']} | {fraction} | {100*row['accuracy_mean']:.2f} | {sd} | {row['calibrated_nll_mean']:.4f} |"
        )
    lines += [
        "",
        "All training inputs are encoded once. The fixed selection/calibration labels are additional to the training fraction; these curves do not establish a proportional reduction in total annotation cost.",
        "",
        "Shared cache cost must be counted once for the study and in full for a cold-start single configuration; do not add the repeated cache column across table rows. Phase clocks omit some orchestration/hash/reload overhead. Training sessions include selection/checkpointing. Deployment still requires Qwen for new inputs.",
        "",
        "CSV includes sensitivity excluding the tuning seed; fixed selection/calibration counts and actual training-size ranges are explicit. costs.json sums unique head trials including extra tuning without counting cache repeatedly.",
        "Full-input latency is measured once per architecture using the 100% first-seed checkpoint, plus original readout. It is not measured independently for every fraction or seed. OS lifetime peak RAM is not an isolated phase peak. Runtime under one day and RTX5050 GPU fit remain empirical questions.",
    ]
    (root / "COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if plots:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for dataset in results:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
            for method in protocol["settings"]["methods"]:
                selected = [
                    row
                    for row in rows
                    if row["dataset"] == dataset and row["method"] == method
                ]
                x = [100 * row["nominal_training_fraction"] for row in selected]
                axes[0].errorbar(
                    x,
                    [100 * r["accuracy_mean"] for r in selected],
                    yerr=[100 * (r["accuracy_sd"] or 0) for r in selected],
                    marker="o",
                    capsize=3,
                    label=method,
                )
                axes[1].plot(
                    x,
                    [r["calibrated_nll_mean"] for r in selected],
                    marker="o",
                    label=method,
                )
            baseline = next(
                row
                for row in rows
                if row["dataset"] == dataset and row["method"] == "readout"
            )
            axes[0].axhline(
                100 * baseline["accuracy_mean"],
                linestyle="--",
                color="gray",
                label="original readout",
            )
            axes[1].axhline(
                baseline["calibrated_nll_mean"],
                linestyle="--",
                color="gray",
                label="original readout",
            )
            for axis in axes:
                axis.set_xlabel("Nominal training fraction (%)")
                axis.legend()
                axis.grid(alpha=0.2)
            axes[0].set_ylim(0, 100)
            axes[1].set_ylim(bottom=0)
            axes[1].ticklabel_format(axis="y", style="plain", useOffset=False)
            axes[0].set_ylabel("Test accuracy (%); error bars = SD")
            axes[1].set_ylabel("Calibrated test NLL")
            fig.suptitle(dataset)
            fig.savefig(root / f"{dataset}_learning_curve.svg")
            fig.savefig(root / f"{dataset}_learning_curve.png", dpi=200)
            plt.close(fig)
    return rows


# Menjalankan ekspor hanya sesudah seluruh evaluasi benar-benar selesai.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/frozen_data_cpu")
    args = parser.parse_args()
    rows = summarize(args.run_dir)
    print(f"Exported {len(rows)} table rows and learning-curve plots.")


if __name__ == "__main__":
    main()
