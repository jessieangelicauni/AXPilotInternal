"""Summarize the completed CPU pilot without significance or scope claims."""

import argparse
import csv
import json
from pathlib import Path


# Memeriksa kesamaan ID dan target sebelum membandingkan dua daftar prediksi.
def paired_counts(first, second):
    left = {row["id"]: row for row in first}
    right = {row["id"]: row for row in second}
    if len(left) != len(first) or len(right) != len(second) or set(left) != set(right):
        raise ValueError("prediction IDs must be unique and aligned")
    counts = dict(
        both_correct=0, first_only_correct=0, second_only_correct=0, both_wrong=0
    )
    for key in left:
        if left[key]["target"] != right[key]["target"]:
            raise ValueError("prediction targets disagree")
        one = left[key]["prediction"] == left[key]["target"]
        two = right[key]["prediction"] == right[key]["target"]
        if one and two:
            counts["both_correct"] += 1
        elif one:
            counts["first_only_correct"] += 1
        elif two:
            counts["second_only_correct"] += 1
        else:
            counts["both_wrong"] += 1
    return counts


# Menulis tabel, perbandingan item, dan contoh kesalahan selection dari pilot yang selesai.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/cpu_sentineg_pilot")
    arguments = parser.parse_args()
    folder = Path(arguments.run_dir)
    report = json.loads((folder / "pilot_report.json").read_text(encoding="utf-8"))
    if report["status"] != "completed":
        raise ValueError("the pilot must finish before summarizing")
    variants = ["baseline", "adapter", "local", "past", "future", "loreft"]
    rows = []
    predictions = {}
    for name in variants:
        value = report["variants"][name]
        if value["status"] != "passed":
            raise ValueError("a pilot variant did not pass")
        rows.append(
            dict(
                variant=name,
                initial_accuracy=value["initial"]["accuracy"],
                accuracy=value["trained"]["accuracy"],
                nll=value["trained"]["nll"],
                brier=value["trained"]["brier"],
                ece=value["trained"]["ece"],
                optimizer_steps=value["steps"],
                wall_seconds=value["wall_seconds"],
            )
        )
        predictions[name] = json.loads(
            (folder / name / "trained_selection.json").read_text(encoding="utf-8")
        )
    with (folder / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    comparisons = {
        "future_vs_baseline": paired_counts(
            predictions["future"], predictions["baseline"]
        ),
        "future_vs_past": paired_counts(predictions["future"], predictions["past"]),
        "future_vs_local": paired_counts(predictions["future"], predictions["local"]),
        "future_vs_adapter": paired_counts(
            predictions["future"], predictions["adapter"]
        ),
        "future_vs_loreft": paired_counts(predictions["future"], predictions["loreft"]),
    }
    (folder / "paired_counts.json").write_text(
        json.dumps(comparisons, indent=2), encoding="utf-8"
    )
    selection = [
        json.loads(line)
        for line in (folder / "selection.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    by_variant = {
        name: {row["id"]: row for row in values} for name, values in predictions.items()
    }
    mistakes = []
    for row in selection:
        expected = row["target"]
        outputs = {
            name: values[row["id"]]["prediction"] for name, values in by_variant.items()
        }
        if any(value != expected for value in outputs.values()):
            mistakes.append(
                dict(
                    id=row["id"],
                    state=row["state"],
                    question=row["question"],
                    options=row["options"],
                    target=expected,
                    predictions=outputs,
                )
            )
    (folder / "selection_errors.json").write_text(
        json.dumps(
            dict(
                source="KoBEST-SentiNeg; pinned source and license in configs/data_sources.json",
                diagnostic_only=True,
                grammatical_annotations=False,
                examples=mistakes,
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    text = [
        "# CPU SentiNeg pilot",
        "",
        "One seed, one epoch, balanced group-preserving train/selection samples. No test or calibration evaluation.",
        "",
        "| Variant | Selection accuracy | NLL | Steps | Wall seconds |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        text.append(
            f'| {row["variant"]} | {100*row["accuracy"]:.2f}% | {row["nll"]:.6f} | {row["optimizer_steps"]} | {row["wall_seconds"]:.1f} |'
        )
    text += [
        "",
        "Future is the first method in each paired comparison:",
        "",
        json.dumps(comparisons, indent=2),
        "",
        "This is a small selection-only pilot. It does not establish statistical significance, grammatical-scope recovery, or novelty. Wall time includes loading, checkpointing, and evaluation; it is not inference latency.",
    ]
    (folder / "SUMMARY.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
