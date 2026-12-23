"""Two-step Qwen memory probe; this is not a benchmark training run."""

import argparse
import json
from pathlib import Path
import torch
from korean_decision.runner import construct
from korean_decision.training import Trainer, atomic_json
from korean_decision.resources import parameter_report


# Mengukur dua update Qwen pada device yang diminta tanpa mengganti CUDA yang gagal dengan CPU.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rtx5050_qwen.json")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--variant", choices=["baseline", "gated", "mlp"], default="gated"
    )
    parser.add_argument("--run-dir", default="artifacts/qwen_memory_probe")
    parser.add_argument("--repeat", type=int, default=16)
    parser.add_argument("--local-files-only", action="store_true")
    arguments = parser.parse_args()
    if arguments.repeat < 1:
        parser.error("--repeat must be positive")
    if arguments.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; GPU memory was not measured")
    torch.set_num_threads(2)
    settings = json.loads(Path(arguments.config).read_text(encoding="utf-8"))
    settings["model"]["variant"] = arguments.variant
    settings["training"].update(
        device=arguments.device, epochs=1, batch_size=1, accumulation=1
    )
    if arguments.device == "cpu":
        settings["training"]["amp"] = "none"
    model, make_batch, config = construct(
        settings, local_files_only=arguments.local_files_only
    )
    rows = []
    for index in range(4):
        rows.append(
            dict(
                id=f"probe:{index}",
                group_id=f"probe:{index}",
                source="synthetic-memory-probe",
                split="train",
                state=("hello " * arguments.repeat) + str(index),
                question="Choose a label.",
                options=["yes", "no"],
                target=index % 2,
            )
        )
    selection = [
        dict(
            rows[0],
            id="selection:0",
            group_id="selection:0",
            split="selection",
            state="selection-only text",
        )
    ]
    prompt_length = make_batch(rows[:1])["input_ids"].shape[1]
    trainer = Trainer(
        model,
        make_batch,
        rows,
        selection,
        config,
        arguments.run_dir,
        experiment=dict(spec=settings, backbone=model.encoder.provenance),
    )
    report = trainer.fit(stop_after_steps=2)
    report.update(
        parameters=parameter_report(model),
        prompt_length=prompt_length,
        batch_size=1,
        research_performance=False,
        gpu_fit_measured=arguments.device == "cuda",
    )
    if arguments.device == "cuda":
        report["below_8gib_for_this_workload"] = (
            report["peak_reserved_bytes"] < 8 * 1024**3
        )
    atomic_json(Path(arguments.run_dir) / "memory_report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
