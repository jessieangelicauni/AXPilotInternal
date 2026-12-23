"""Run the implemented decision workflow on CPU using small random Qwen weights."""

import argparse
import copy
from dataclasses import asdict
import gc
import json
from pathlib import Path
import subprocess
import sys
import torch
from korean_decision.runner import construct
from korean_decision.training import (
    Trainer,
    atomic_json,
    load_checkpoint,
    load_model_weights,
    predict,
)
from korean_decision.records import read_records, reject_overlap
from korean_decision.evaluation import fit_temperature, metrics
from korean_decision.answer_order import check_answer_order
from korean_decision.profiling import make_probe_batch, measure_inference
from korean_decision.resources import parameter_report
from korean_decision.model import decision_loss


# Memeriksa semua gradien trainable agar kegagalan backward tidak tertutup oleh optimizer.
def check_gradients(model):
    for name, value in model.named_parameters():
        if value.requires_grad and (
            value.grad is None or not torch.isfinite(value.grad).all()
        ):
            raise FloatingPointError("missing or nonfinite gradient: " + name)


# Menjalankan setiap varian dari partial training sampai evaluasi dan probe panjang CPU.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/cpu_check")
    arguments = parser.parse_args()
    folder = Path(arguments.output)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("choose a new CPU-check output folder")
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "examples/qwen_synthetic.py"], check=True)
    torch.set_num_threads(2)
    settings = json.loads(
        Path("configs/cpu_qwen_smoke.json").read_text(encoding="utf-8")
    )
    data_folder = Path("artifacts/context_smoke")
    data = {
        split: read_records(data_folder / f"{split}.jsonl", split=split)
        for split in ["train", "selection", "calibration", "test"]
    }
    results = {}
    for variant in ["baseline", "adapter", "local", "past", "future", "loreft"]:
        try:
            spec = copy.deepcopy(settings)
            spec["model"]["variant"] = variant
            model, make_batch, config = construct(spec, local_files_only=True)
            spec["training"] = asdict(config)
            metadata = dict(spec=spec, backbone=model.encoder.provenance)
            run = folder / variant
            trainer = Trainer(
                model,
                make_batch,
                data["train"],
                data["selection"],
                config,
                run,
                experiment=metadata,
            )
            partial = trainer.fit(stop_after_steps=2)
            assert partial["status"] == "partial"
            del trainer, model
            gc.collect()
            model, make_batch, config = construct(spec, local_files_only=True)
            trainer = Trainer(
                model,
                make_batch,
                data["train"],
                data["selection"],
                config,
                run,
                experiment=metadata,
            )
            complete = trainer.fit(resume=run / "partial.pt")
            assert complete["status"] == "completed" and complete["global_step"] == 8
            checkpoint = load_checkpoint(run / "best.pt")
            assert checkpoint["format_version"] == 4
            reject_overlap(data["calibration"], checkpoint["data"])
            reject_overlap(data["test"], checkpoint["data"])
            load_model_weights(model, checkpoint)
            calibration = predict(model, data["calibration"], make_batch, device="cpu")
            temperature = fit_temperature(
                [row["logits"] for row in calibration],
                [row["target"] for row in calibration],
            )
            predictions = predict(model, data["test"], make_batch, device="cpu")
            scores = metrics(
                [row["logits"] for row in predictions],
                [row["target"] for row in predictions],
                temperature=temperature,
            )

            # Mengambil prediksi urutan alternatif dari checkpoint yang sama.
            def changed_predictions(changed):
                return predict(model, changed, make_batch, device="cpu")

            order = check_answer_order(data["test"], changed_predictions, predictions)
            probes = []
            for length in [32, 128, 256]:
                batch = make_probe_batch(model, length)
                latency = measure_inference(model, batch, warmup=1, repeats=3)
                model.train()
                optimizer = torch.optim.AdamW(
                    [value for value in model.parameters() if value.requires_grad],
                    lr=1e-4,
                )
                for _ in range(2):
                    optimizer.zero_grad(set_to_none=True)
                    loss = decision_loss(model(**batch), torch.tensor([0]))
                    loss.backward()
                    check_gradients(model)
                    optimizer.step()
                probes.append(
                    dict(
                        length=length,
                        backward_steps=2,
                        finite_loss=float(loss.detach()),
                        latency=latency,
                    )
                )
            results[variant] = dict(
                status="passed",
                checkpoint_format=4,
                resumed_steps=complete["global_step"],
                parameters=parameter_report(model),
                temperature=temperature,
                synthetic_test_metrics=scores,
                answer_order=order,
                probes=probes,
            )
            del optimizer, trainer, model
            gc.collect()
            print(
                variant
                + ": CPU forward/backward, resume, calibration, answer order, and lengths 32/128/256 passed",
                flush=True,
            )
        except Exception as error:
            results[variant] = dict(status="failed", error=repr(error))
            print(variant + ": FAILED " + repr(error), flush=True)
        atomic_json(
            folder / "report.json",
            dict(
                diagnostic_random_weights=True,
                pretrained_model_executed=False,
                gpu_measured=False,
                research_performance=False,
                variants=results,
            ),
        )
    if any(result["status"] != "passed" for result in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
