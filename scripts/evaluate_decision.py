"""Fit temperature on calibration and evaluate the frozen test split."""

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import torch
from korean_decision.runner import construct
from korean_decision.records import read_records, manifest, reject_overlap
from korean_decision.training import (
    atomic_json,
    load_checkpoint,
    load_model_weights,
    predict,
)
from korean_decision.evaluation import metrics, fit_temperature
from korean_decision.answer_order import check_answer_order


# Memasang temperature pada calibration saja atau mengevaluasi test dengan artifact yang dibekukan.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", choices=["calibration", "test"], required=True)
    parser.add_argument("--calibration-artifact")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--check-answer-order", action="store_true")
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    if arguments.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if arguments.split == "calibration" and arguments.calibration_artifact:
        parser.error("calibration fitting does not accept a previous artifact")
    if arguments.split == "test" and not arguments.calibration_artifact:
        parser.error("test requires a frozen calibration artifact")
    if arguments.check_answer_order and arguments.split != "test":
        parser.error("answer-order diagnostics require frozen test evaluation")
    checkpoint = load_checkpoint(arguments.checkpoint)
    settings = copy.deepcopy(checkpoint["experiment"]["spec"])
    settings["training"].update(device=arguments.device, amp="none")
    rows = read_records(arguments.data, split=arguments.split)
    reject_overlap(rows, checkpoint["data"])
    digest = hashlib.sha256()
    with Path(arguments.checkpoint).open("rb") as file:
        while True:
            block = file.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    checkpoint_id = digest.hexdigest()
    if arguments.split == "test":
        calibration = json.loads(
            Path(arguments.calibration_artifact).read_text(encoding="utf-8")
        )["calibration"]
        if calibration["checkpoint_sha256"] != checkpoint_id:
            raise ValueError("calibration belongs to a different checkpoint")
        reject_overlap(rows, calibration["data"])
        temperature = calibration["temperature"]
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("invalid frozen temperature")
    model, make_batch, _ = construct(
        settings, local_files_only=arguments.local_files_only
    )
    if asdict(model.config) != checkpoint["model_config"]:
        raise ValueError("checkpoint architecture mismatch")
    load_model_weights(model, checkpoint)
    model.to(arguments.device)
    predictions = predict(model, rows, make_batch, device=arguments.device)
    logits = [row["logits"] for row in predictions]
    targets = [row["target"] for row in predictions]
    if arguments.split == "calibration":
        temperature = fit_temperature(logits, targets)
        calibration = dict(
            checkpoint_sha256=checkpoint_id,
            temperature=temperature,
            data=manifest({"calibration": rows}),
            fitting="bounded scalar NLL minimization",
        )
    report = dict(
        split=arguments.split,
        checkpoint_sha256=checkpoint_id,
        device=arguments.device,
        evaluation_precision=model.evaluation_precision,
        training_seed=checkpoint["config"]["seed"],
        experiment=checkpoint["experiment"],
        training_config=checkpoint["config"],
        training_data=checkpoint["data"],
        raw=metrics(logits, targets),
        calibrated=metrics(logits, targets, temperature=temperature),
        calibration=calibration,
        predictions=predictions,
        data=manifest({arguments.split: rows}),
    )
    if arguments.check_answer_order:
        # Menilai urutan alternatif tanpa mengubah checkpoint atau temperature.
        def predict_changed(changed):
            return predict(model, changed, make_batch, device=arguments.device)

        report["answer_order"] = check_answer_order(rows, predict_changed, predictions)
    atomic_json(arguments.output, report)
    summary = {"split": arguments.split}
    for name in ["raw", "calibrated"]:
        summary[name] = {
            key: report[name][key]
            for key in ["count", "accuracy", "nll", "brier", "ece"]
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
