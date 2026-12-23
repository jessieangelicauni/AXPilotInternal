"""Descriptive selection-only screening tables; never final-test claims."""

import csv
import json
from pathlib import Path
import statistics
from .empirical import checksum
from .training import atomic_json


# Menyusun tabel selection dan selisih pasangan tanpa memilih pemenang penelitian otomatis.
def summarize(root):
    root = Path(root)
    status = json.loads((root / "status.json").read_text())
    if (
        status.get("status") != "screening_completed"
        or status.get("mode") != "screening_selection_only"
    ):
        raise ValueError("completed selection-only screening required")
    protocol = json.loads((root / "protocol.json").read_text())
    result = json.loads((root / "screening_results.json").read_text())
    if (
        status.get("status") != "screening_completed"
        or status.get("mode") != "screening_selection_only"
        or protocol.get("mode") != "screening_selection_only"
        or result.get("scope") != "screening_selection_only"
        or status.get("calibration_read") is not False
        or status.get("test_read") is not False
    ):
        raise ValueError("completed selection-only screening required")
    records = result["records"]
    settings = protocol["settings"]
    expected = {
        (dataset, fraction, seed, method)
        for dataset in protocol["datasets"]
        for fraction in settings["fractions"]
        for seed in settings["seeds"]
        for method in settings["methods"]
    }
    actual = {(r["dataset"], r["fraction"], r["seed"], r["method"]) for r in records}
    if actual != expected or len(records) != len(expected):
        raise ValueError("missing or duplicate screening condition")
    by_key = {}
    for record in records:
        if record["scope"] != "screening_selection_only":
            raise ValueError("mixed metric scope")
        path = Path(record["selection_report"])
        if path.name != "selection_report.json" or not path.resolve().is_relative_to(
            root.resolve()
        ):
            raise ValueError(
                "selection report must stay inside the screening directory"
            )
        report = json.loads(path.read_text())
        checkpoint = path.parent / "best.pt"
        if (
            report.get("scope") != "screening_selection_only"
            or report.get("temperature_fitted") is not False
            or report.get("calibration_read") is not False
            or report.get("test_read") is not False
            or checksum(checkpoint) != record["checkpoint_sha256"]
            or report["checkpoint_sha256"] != record["checkpoint_sha256"]
            or report["raw_selection"] != record["raw_selection"]
        ):
            raise ValueError("screening report or checkpoint changed")
        by_key[
            (record["dataset"], record["fraction"], record["seed"], record["method"])
        ] = report
    rows = []
    pairs = []
    costs = {}
    for dataset in protocol["datasets"]:
        ledger = json.loads(
            (root / dataset / "fit_cache/screening_cache_sessions.json").read_text()
        )
        costs[dataset] = dict(
            cache_recorded_wall_seconds=sum(row["wall_seconds"] or 0 for row in ledger),
            cache_sessions_with_unclosed_clock=sum(
                row["wall_seconds"] is None for row in ledger
            ),
            head_session_seconds=sum(
                r["head_session_seconds"] for r in records if r["dataset"] == dataset
            ),
            cache_bytes=json.loads(
                (root / dataset / "fit_cache/index.json").read_text()
            )["cache_bytes"],
            note="Includes recorded retries. RAM is process-lifetime peak where available; cached scoring is not deployment latency.",
        )
        for fraction in settings["fractions"]:
            differences = []
            for seed in settings["seeds"]:
                left = by_key[(dataset, fraction, seed, "linear")]["predictions"]
                right = by_key[(dataset, fraction, seed, "adapter")]["predictions"]
                if [(r["id"], r["target"]) for r in left] != [
                    (r["id"], r["target"]) for r in right
                ]:
                    raise ValueError("paired selection examples differ")
                differences.append(
                    sum(
                        int(b["prediction"] == b["target"])
                        - int(a["prediction"] == a["target"])
                        for a, b in zip(left, right)
                    )
                    / len(left)
                )
            pairs.append(
                dict(
                    dataset=dataset,
                    fraction=fraction,
                    accuracy_adapter_minus_linear_mean=statistics.mean(differences),
                    per_seed_differences=differences,
                    positive_seeds=sum(x > 0 for x in differences),
                    tied_seeds=sum(x == 0 for x in differences),
                    negative_seeds=sum(x < 0 for x in differences),
                    note="Descriptive selection difference, no p-value, confidence interval, automatic go/no-go or test claim.",
                )
            )
            for method in settings["methods"]:
                selected = [
                    r
                    for r in records
                    if r["dataset"] == dataset
                    and r["fraction"] == fraction
                    and r["method"] == method
                ]
                accuracy = [r["raw_selection"]["accuracy"] for r in selected]
                rows.append(
                    dict(
                        dataset=dataset,
                        method=method,
                        nominal_train_fraction=fraction,
                        seeds=len(selected),
                        train_examples_min=min(
                            r["training_examples"] for r in selected
                        ),
                        train_examples_max=max(
                            r["training_examples"] for r in selected
                        ),
                        selection_examples=selected[0]["selection_examples"],
                        accuracy_mean=statistics.mean(accuracy),
                        accuracy_sd=statistics.stdev(accuracy),
                        macro_f1_mean=statistics.mean(
                            r["raw_selection"]["macro_f1"] for r in selected
                        ),
                        raw_nll_mean=statistics.mean(
                            r["raw_selection"]["nll"] for r in selected
                        ),
                        raw_brier_mean=statistics.mean(
                            r["raw_selection"]["brier"] for r in selected
                        ),
                        raw_ece_mean=statistics.mean(
                            r["raw_selection"]["ece"] for r in selected
                        ),
                        head_parameters=selected[0]["head_parameters"],
                        backbone_trainable_parameters=0,
                        head_session_seconds_mean=statistics.mean(
                            r["head_session_seconds"] for r in selected
                        ),
                        metric_scope="selection_only_uncalibrated",
                    )
                )
    with (root / "SELECTION_SUMMARY.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Screening: SELECTION ONLY",
        "",
        "Not independent test results. No temperature fitting. Selection chose checkpoints; NLL/ECE/Brier are optimistic diagnostics.",
        "",
        "| Dataset | Head | Train fraction | Selection accuracy mean (%) | SD (pp) | Raw NLL | Head fit mean seconds |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['method']} | {100*row['nominal_train_fraction']:.0f}% | {100*row['accuracy_mean']:.2f} | {100*row['accuracy_sd']:.2f} | {row['raw_nll_mean']:.4f} | {row['head_session_seconds_mean']:.2f} |"
        )
    lines += [
        "",
        "Three seeds mix subset sampling and training-order variation; this SD is not a confidence interval. A single fixed learning rate does not establish an exhaustive comparison of either head.",
        "",
        "Head time excludes shared feature extraction. See SCREENING_COSTS.json for the cache ledger; count it once, or in full for a cold-start configuration. Recorded phase costs are not a guarantee of complete wall-time accounting across hard kills.",
        "",
        "Selection labels remain full-sized at both train fractions. There is no final-model promotion or automatic conclusion about novelty/publication. Calibration/test remain reserved for a separately frozen confirmatory protocol.",
    ]
    (root / "SELECTION_SUMMARY.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    atomic_json(
        root / "SELECTION_PAIRED_DIFFERENCES.json",
        dict(scope="selection_only_uncalibrated", comparisons=pairs),
    )
    atomic_json(
        root / "SCREENING_COSTS.json",
        dict(scope="selection_only_uncalibrated", datasets=costs),
    )
    return rows
