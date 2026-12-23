"""Train one variant per process; selection NLL is the only stopping metric."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import torch
from korean_decision.records import read_records, manifest
from korean_decision.runner import construct
from korean_decision.training import Trainer, atomic_json


# Menjalankan satu varian eksperimen dari pengaturan dan data yang diberikan, dengan
# opsi resume dan checkpoint.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rtx5050_qwen.json")
    parser.add_argument("--train", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--stop-after-steps", type=int)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--amp", choices=["none", "bf16", "fp16"])
    parser.add_argument(
        "--variant",
        choices=["baseline", "gated", "mlp"],
    )
    parser.add_argument(
        "--update-type",
        choices=["projection", "gated_linear", "residual_mlp", "identity"],
    )
    parser.add_argument("--seed", type=int)
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    settings = json.loads(Path(arguments.config).read_text(encoding="utf-8"))
    for key in ("device", "amp", "seed"):
        if getattr(arguments, key) is not None:
            settings["training"][key] = getattr(arguments, key)
    for key in ("variant", "update_type"):
        if getattr(arguments, key) is not None:
            settings["model"][key] = getattr(arguments, key)
    # Fail before loading weights if CUDA/data requirements are unmet.
    if (
        settings["training"].get("device", "cuda") == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA unavailable; explicitly use --device cpu --amp none for CPU verification"
        )
    train = read_records(
        arguments.train,
        split="train",
    )
    selection = read_records(
        arguments.selection,
        split="selection",
    )
    manifest(
        {"train": train, "selection": selection},
    )
    model, make_batch, config = construct(
        settings, local_files_only=arguments.local_files_only
    )
    settings["training"] = asdict(config)
    # Provenance includes the pinned loader's resolved revision, not only a name.
    metadata = dict(spec=settings, backbone=model.encoder.provenance)
    directory = Path(arguments.run_dir)
    if not arguments.resume and (directory / "experiment.json").exists():
        raise FileExistsError(
            "existing experiment directory; choose a new run or resume"
        )
    trainer = Trainer(
        model, make_batch, train, selection, config, directory, experiment=metadata
    )
    report = trainer.fit(
        resume=arguments.resume, stop_after_steps=arguments.stop_after_steps
    )
    atomic_json(directory / "experiment.json", metadata)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
