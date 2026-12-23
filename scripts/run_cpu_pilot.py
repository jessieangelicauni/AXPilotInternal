"""Run a small real-data SentiNeg pilot on train/selection only."""

import argparse
from collections import Counter
import copy
from dataclasses import asdict
import gc
import json
import math
from pathlib import Path
import time
import torch
from korean_decision.pilot import choose_groups
from korean_decision.records import read_records, manifest
from korean_decision.runner import construct
from korean_decision.training import (
    Trainer,
    atomic_json,
    load_checkpoint,
    load_model_weights,
    predict,
)
from korean_decision.evaluation import metrics


# Menghitung metrik selection tanpa fitting temperature atau membaca test.
def score_predictions(predictions):
    return metrics(
        [row["logits"] for row in predictions], [row["target"] for row in predictions]
    )


# Menjalankan enam varian dengan data, seed, langkah, dan precision CPU yang sama.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/kobest_sentineg")
    parser.add_argument("--output", default="runs/cpu_sentineg_pilot")
    parser.add_argument("--train-limit", type=int, default=64)
    parser.add_argument("--selection-limit", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    if arguments.threads < 1:
        parser.error("threads must be positive")
    output = Path(arguments.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("choose a new pilot output folder")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(arguments.threads)
    data_dir = Path(arguments.data_dir)
    train = choose_groups(
        read_records(data_dir / "train.jsonl", split="train"),
        arguments.train_limit,
        arguments.seed,
    )
    selection = choose_groups(
        read_records(data_dir / "selection.jsonl", split="selection"),
        arguments.selection_limit,
        arguments.seed + 1,
    )
    data = manifest(dict(train=train, selection=selection))
    for split, rows in [("train", train), ("selection", selection)]:
        (output / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
    settings = json.loads(Path("configs/rtx5050_qwen.json").read_text(encoding="utf-8"))
    settings["model"]["load_dtype"] = "float32"
    settings["training"].update(
        device="cpu",
        amp="none",
        epochs=1,
        batch_size=1,
        accumulation=8,
        patience=1,
        checkpoint_every=4,
        seed=arguments.seed,
    )
    report = dict(
        status="running",
        pilot_only=True,
        research_conclusions=False,
        test_evaluated=False,
        calibration_used=False,
        seed=arguments.seed,
        sample_counts=dict(train=len(train), selection=len(selection)),
        class_counts=dict(
            train=dict(Counter(row["target"] for row in train)),
            selection=dict(Counter(row["target"] for row in selection)),
        ),
        data=data,
        variants={},
    )
    atomic_json(output / "pilot_report.json", report)
    for variant in ["baseline", "adapter", "local", "past", "future", "loreft"]:
        started = time.perf_counter()
        spec = copy.deepcopy(settings)
        spec["model"]["variant"] = variant
        run = output / variant
        run.mkdir()
        atomic_json(run / "config.json", spec)
        print(
            f"Starting {variant}: {len(train)} train / {len(selection)} selection",
            flush=True,
        )
        try:
            model, make_batch, config = construct(spec, local_files_only=True)
            spec["training"] = asdict(config)
            initial = predict(model, selection, make_batch, device="cpu", batch_size=4)
            atomic_json(run / "initial_selection.json", initial)
            print(
                variant + ": initial selection scored; starting CPU training",
                flush=True,
            )
            trainer = Trainer(
                model,
                make_batch,
                train,
                selection,
                config,
                run,
                experiment=dict(spec=spec, backbone=model.encoder.provenance),
            )
            first = trainer.fit(stop_after_steps=4)
            assert first["status"] == "partial"
            print(
                variant + ": four optimizer steps completed; checking resume",
                flush=True,
            )
            del trainer, model
            gc.collect()
            model, make_batch, config = construct(spec, local_files_only=True)
            trainer = Trainer(
                model,
                make_batch,
                train,
                selection,
                config,
                run,
                experiment=dict(spec=spec, backbone=model.encoder.provenance),
            )
            final = trainer.fit(resume=run / "partial.pt")
            assert final["status"] == "completed"
            assert final["global_step"] == math.ceil(len(train) / config.accumulation)
            load_model_weights(model, load_checkpoint(run / "best.pt"))
            trained = predict(model, selection, make_batch, device="cpu", batch_size=4)
            atomic_json(run / "trained_selection.json", trained)
            before, after = score_predictions(initial), score_predictions(trained)
            result = dict(
                status="passed",
                steps=final["global_step"],
                initial=before,
                trained=after,
                train_nll=trainer.state["history"][-1]["train_nll"],
                wall_seconds=time.perf_counter() - started,
                config=spec,
            )
            report["variants"][variant] = result
            atomic_json(output / "pilot_report.json", report)
            print(
                f'{variant}: completed; selection accuracy {before["accuracy"]:.4f} -> {after["accuracy"]:.4f}; NLL {before["nll"]:.4f} -> {after["nll"]:.4f}',
                flush=True,
            )
            del trainer, model
            gc.collect()
        except Exception as error:
            report["status"] = "failed"
            report["variants"][variant] = dict(status="failed", error=repr(error))
            atomic_json(output / "pilot_report.json", report)
            raise
    report["status"] = "completed"
    future = report["variants"]["future"]["trained"]
    past = report["variants"]["past"]["trained"]
    report["descriptive_future_minus_past"] = dict(
        accuracy=future["accuracy"] - past["accuracy"],
        nll=future["nll"] - past["nll"],
        inference="single-seed pilot on selection; no significance or novelty claim",
    )
    atomic_json(output / "pilot_report.json", report)
    print("Pilot completed. Test and calibration were not evaluated.", flush=True)


if __name__ == "__main__":
    main()
