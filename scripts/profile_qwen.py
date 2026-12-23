"""Measure full forward latency and two training updates at exact token lengths."""

import argparse
import copy
import gc
import json
from pathlib import Path
import platform
import torch
from korean_decision.runner import construct
from korean_decision.training import Trainer, atomic_json
from korean_decision.resources import parameter_report
from korean_decision.profiling import make_probe_batch, measure_inference


# Memeriksa konfigurasi lalu mengukur tiap panjang dengan model yang dimuat ulang.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rtx5050_qwen.json")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--variant",
        choices=["baseline", "adapter", "local", "past", "future", "loreft"],
        default="future",
    )
    parser.add_argument("--run-dir", default="artifacts/qwen_memory_probe")
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--local-files-only", action="store_true")
    arguments = parser.parse_args()
    settings = json.loads(Path(arguments.config).read_text(encoding="utf-8"))
    if len(set(arguments.lengths)) != len(arguments.lengths) or any(
        not 2 <= length <= settings["model"]["max_length"]
        for length in arguments.lengths
    ):
        parser.error("lengths must be unique and fit the configured prompt limit")
    if arguments.batch_size < 1 or arguments.warmup < 1 or arguments.repeats < 2:
        parser.error("invalid batch size or timing repetitions")
    if arguments.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no GPU measurements performed")
    folder = Path(arguments.run_dir)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("use a new probe directory")
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    results = []
    report = dict(
        synthetic_workload=True,
        research_performance=False,
        gpu_fit_measured=False,
        loading_peak_measured=False,
        torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda,
        python_version=platform.python_version(),
        device=arguments.device,
        settings=settings,
        workloads=results,
    )
    if arguments.device == "cuda":
        report["gpu_name"] = torch.cuda.get_device_name()
        report["gpu_total_bytes"] = torch.cuda.get_device_properties(0).total_memory
    for length in arguments.lengths:
        model = trainer = None
        result = dict(
            prompt_length=length, batch_size=arguments.batch_size, phase="loading"
        )
        try:
            local = copy.deepcopy(settings)
            local["model"]["variant"] = arguments.variant
            local["training"].update(
                device=arguments.device,
                epochs=1,
                batch_size=arguments.batch_size,
                accumulation=1,
            )
            if arguments.device == "cpu":
                local["training"]["amp"] = "none"
            model, _, config = construct(
                local, local_files_only=arguments.local_files_only
            )
            model.to(arguments.device)
            result["parameters"] = parameter_report(model)
            batch = make_probe_batch(model, length, arguments.batch_size)
            result["phase"] = "inference"
            result["inference"] = measure_inference(
                model, batch, warmup=arguments.warmup, repeats=arguments.repeats
            )

            # Memakai token dengan panjang tepat sambil memisahkan metadata train dan selection.
            def make_batch(rows):
                return make_probe_batch(model, length, len(rows))

            train = [
                dict(
                    id=f"train:{i}",
                    group_id=f"train:{i}",
                    source="synthetic-probe",
                    split="train",
                    state=f"training item {i}",
                    question="choose",
                    options=["a", "b", "c"],
                    target=i % 3,
                )
                for i in range(2 * arguments.batch_size)
            ]
            selection = [
                dict(
                    train[0],
                    id="selection",
                    group_id="selection",
                    split="selection",
                    state="selection only",
                )
            ]
            result["phase"] = "training"
            trainer = Trainer(
                model,
                make_batch,
                train,
                selection,
                config,
                folder / f"length_{length}",
                experiment=dict(spec=local, backbone=model.encoder.provenance),
            )
            result["training"] = trainer.fit(stop_after_steps=2)
            result["status"] = "completed"
            if arguments.device == "cuda":
                report["gpu_fit_measured"] = True
                result["below_8gib_for_this_workload"] = (
                    max(
                        result["inference"]["peak_reserved_bytes"],
                        result["training"]["peak_reserved_bytes"],
                    )
                    < 8 * 1024**3
                )
        except torch.OutOfMemoryError:
            result["status"] = "out_of_memory"
            if arguments.device == "cuda":
                report["gpu_fit_measured"] = True
                result["below_8gib_for_this_workload"] = False
        finally:
            trainer = model = None
            if "batch" in locals():
                del batch
            gc.collect()
            if arguments.device == "cuda":
                torch.cuda.empty_cache()
        results.append(result)
        atomic_json(folder / "memory_report.json", report)
    print(json.dumps(report, indent=2))
    if any(item["status"] != "completed" for item in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
