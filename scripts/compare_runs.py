"""Paired multi-seed accuracy effect intervals from saved test predictions."""

import argparse
import json
from pathlib import Path
from korean_decision.evaluation import multiseed_cluster_bootstrap
from korean_decision.training import atomic_json


# Membandingkan laporan dua metode dengan seed dan protokol yang cocok agar selisih
# hasil tidak tercampur perubahan eksperimen.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", nargs="+", required=True)
    parser.add_argument("--b", nargs="+", required=True)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()

    # Membaca laporan test lalu mengelompokkannya berdasarkan seed training.
    def read(paths):
        reports = [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]
        if len({row["training_seed"] for row in reports}) != len(reports):
            raise ValueError("duplicate seed")
        if any(row["split"] != "test" for row in reports):
            raise ValueError("comparison requires held-out test reports")
        return {row["training_seed"]: row for row in reports}

    reports_a, reports_b = read(arguments.a), read(arguments.b)
    if set(reports_a) != set(reports_b):
        raise ValueError("seed sets must match")
    reference = next(iter(reports_a.values()))
    rows = sorted(reference["predictions"], key=lambda row: row["id"])

    # Memeriksa kesamaan protokol dan urutan contoh sebelum mengambil prediksi untuk
    # perbandingan.
    def aligned(report):
        # Mengambil pengaturan training selain seed dan device agar metode dapat
        # dibandingkan dengan aturan yang sama.
        def training_protocol(value):
            return {
                key: item
                for key, item in value["training_config"].items()
                if key not in ("seed", "device")
            }

        if (
            training_protocol(report) != training_protocol(reference)
            or report["training_data"] != reference["training_data"]
            or report["experiment"].get("design")
            != reference["experiment"].get("design")
            or report.get("evaluation_precision")
            != reference.get("evaluation_precision")
        ):
            raise ValueError(
                "different training protocol/data; principal comparison would be confounded"
            )
        model_spec, reference_spec = (
            report["experiment"]["spec"]["model"],
            reference["experiment"]["spec"]["model"],
        )
        if any(
            model_spec.get(key) != reference_spec.get(key)
            for key in (
                "max_length",
                "backbone",
                "checkpoint",
                "revision",
                "lora_rank",
                "head_rank",
                "lora_alpha",
                "load_dtype",
            )
        ):
            raise ValueError("different length/capacity protocol")
        predictions = sorted(report["predictions"], key=lambda row: row["id"])
        if len(predictions) != len(rows) or len(
            {row["id"] for row in predictions}
        ) != len(rows):
            raise ValueError("duplicate/missing item IDs")
        if report["data"] != reference["data"] or report["split"] != reference["split"]:
            raise ValueError("different evaluation data")
        if any(
            any(
                expected_row[field] != actual_row[field]
                for field in ("id", "group_id", "target")
            )
            for expected_row, actual_row in zip(rows, predictions)
        ):
            raise ValueError("item alignment mismatch")
        return [row["prediction"] for row in predictions]

    report = multiseed_cluster_bootstrap(
        rows,
        [aligned(reports_a[seed]) for seed in sorted(reports_a)],
        [aligned(reports_b[seed]) for seed in sorted(reports_b)],
        replicates=arguments.replicates,
    )
    report.update(training_seeds=sorted(reports_a))
    atomic_json(arguments.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
