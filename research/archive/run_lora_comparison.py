"""Sequential full-data study with tuning, resume, sealed selection and final evaluation."""

import argparse
import copy
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import platform
import time
import traceback
import torch
from korean_decision.config import ModelConfig
from korean_decision.empirical import (
    build_cache,
    read_cache,
    CachedHead,
    cached_batch,
    identity,
    checksum,
    score,
    memory_report,
    FullHead,
    profile_inputs,
)
from korean_decision.evaluation import fit_temperature, multiseed_cluster_bootstrap
from korean_decision.records import read_records, manifest, reject_overlap
from korean_decision.runner import construct
from korean_decision.training import (
    Trainer,
    TrainConfig,
    atomic_json,
    load_checkpoint,
    load_model_weights,
    predict,
    seed_everything,
)


# Membaca partisi tanpa mengambil subset dan menolak kebocoran antarbagian.
def read_parts(folder, names):
    rows = {
        name: read_records(Path(folder) / f"{name}.jsonl", split=name) for name in names
    }
    manifest(rows)
    return rows


# Menjalankan satu trial dengan resume atomik dan mencatat seluruh waktu sesi termasuk loading.
def train_trial(root, dataset, parts, variant, seed, rate, device, cache=None):
    directory = root / dataset / variant / f"lr_{rate:g}_seed_{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    outcome = directory / "outcome.json"
    if outcome.exists():
        old = json.loads(outcome.read_text())
        if old["status"] == "completed":
            if (
                old.get("fit_data") != manifest(parts)
                or checksum(directory / "best.pt") != old["checkpoint_sha256"]
            ):
                raise ValueError("completed trial data or checkpoint changed")
            return old
    started = time.perf_counter()
    seed_everything(seed)
    is_head = variant != "lora"
    settings = json.loads(Path("configs/rtx5050_efficiency_lora.json").read_text())
    settings["model"].update(
        variant="baseline",
        max_length=4096,
        load_dtype="float32",
        gradient_checkpointing=False,
    )
    settings["training"].update(
        device=device,
        amp="none",
        seed=seed,
        learning_rate=rate,
        batch_size=8 if is_head else 1,
        accumulation=1 if is_head else 8,
        epochs=10,
        patience=3,
        checkpoint_every=20,
    )
    if is_head:
        index, table, weights = cache
        model = CachedHead(ModelConfig(**index["model_config"]), weights, variant)

        # Memakai ID contoh untuk mengambil fitur tanpa memberikan target pada head.
        def make_batch(rows):
            return cached_batch(rows, table, len(weights))

        config = TrainConfig(**settings["training"])
        experiment = dict(
            study="empirical-v1",
            variant=variant,
            source_id=index["source_id"],
            base_parameters=index["parameters"],
            cache_sha256=checksum(root / dataset / "fit_cache/index.json"),
        )
    else:
        model, make_batch, config = construct(settings, local_files_only=True)
        experiment = dict(
            study="empirical-v1",
            variant=variant,
            spec=settings,
            backbone=model.encoder.provenance,
        )
    construction_seconds = time.perf_counter() - started
    trainer = Trainer(
        model,
        make_batch,
        parts["train"],
        parts["selection"],
        config,
        directory,
        experiment=experiment,
    )
    last = directory / "last.pt"
    try:
        report = trainer.fit(resume=last if last.exists() else None)
    except BaseException as error:
        failed_file = directory / "failed_sessions.json"
        failed = json.loads(failed_file.read_text()) if failed_file.exists() else []
        failed.append(
            dict(
                seconds=time.perf_counter() - started,
                construction_seconds=construction_seconds,
                error=type(error).__name__ + ": " + str(error),
                memory=memory_report(),
            )
        )
        atomic_json(failed_file, failed)
        raise
    previous = []
    session_file = directory / "sessions.json"
    if session_file.exists():
        previous = json.loads(session_file.read_text())
    previous.append(
        dict(
            seconds=time.perf_counter() - started,
            construction_seconds=construction_seconds,
            status=report["status"],
            memory=memory_report(),
            timestamp=time.time(),
        )
    )
    atomic_json(session_file, previous)
    result = dict(
        status=report["status"],
        fit_data=manifest(parts),
        variant=variant,
        seed=seed,
        learning_rate=rate,
        best_selection_nll=report["best_selection_nll"],
        directory=str(directory),
        total_recorded_session_seconds=sum(row["seconds"] for row in previous),
        checkpoint_sha256=(
            checksum(directory / "best.pt")
            if (directory / "best.pt").exists()
            else None
        ),
        trainable_parameters=report["trainable_parameters"],
        epoch=report["epoch"],
        global_step=report["global_step"],
        memory=memory_report(),
    )
    atomic_json(outcome, result)
    del trainer, model, make_batch
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    print(
        f"completed {dataset}/{variant} lr={rate:g} seed={seed}: selection NLL {result['best_selection_nll']:.6f}",
        flush=True,
    )
    return result


# Menilai checkpoint yang telah dipilih; calibration hanya memasang temperature.
def evaluate_selected(
    root, dataset, parts, variant, selected, device, fit_cache, final_cache
):
    target = root / dataset / "final" / variant / f"seed_{selected['seed']}.json"
    if target.exists():
        saved = json.loads(target.read_text())
        if saved["checkpoint_sha256"] != selected["checkpoint_sha256"]:
            raise ValueError("final checkpoint changed")
        return saved
    checkpoint_path = Path(selected["directory"]) / "best.pt"
    if checksum(checkpoint_path) != selected["checkpoint_sha256"]:
        raise ValueError("selected checkpoint changed before final evaluation")
    checkpoint = load_checkpoint(checkpoint_path)
    started = time.perf_counter()
    if variant != "lora":
        index, _, weights = fit_cache
        _, table, other = final_cache
        torch.testing.assert_close(weights, other, rtol=0, atol=0)
        model = CachedHead(ModelConfig(**index["model_config"]), weights, variant)
        model.load_state_dict(checkpoint["model"], strict=True)
        model.to(device)

        # Mengambil fitur final dari cache terpisah yang dibuat sesudah pilihan model disegel.
        def make_batch(rows):
            return cached_batch(rows, table, len(weights))

    else:
        settings = copy.deepcopy(checkpoint["experiment"]["spec"])
        model, make_batch, _ = construct(settings, local_files_only=True)
        load_model_weights(model, checkpoint)
        model.to(device)
    reports = {}
    for split in ["calibration", "test"]:
        predictions = predict(
            model,
            parts[split],
            make_batch,
            device=device,
            batch_size=8 if variant != "lora" else 1,
        )
        logits = [row["logits"] for row in predictions]
        targets = [row["target"] for row in predictions]
        if split == "calibration":
            temperature = fit_temperature(logits, targets)
        reports[split] = dict(
            raw=score(logits, targets),
            calibrated=score(logits, targets, temperature),
            predictions=predictions,
        )
    result = dict(
        variant=variant,
        seed=selected["seed"],
        checkpoint_sha256=selected["checkpoint_sha256"],
        temperature=temperature,
        fit_data=checkpoint["data"],
        final_data=manifest(parts),
        calibration=reports["calibration"],
        test=reports["test"],
        final_evaluation_seconds=time.perf_counter() - started,
        cached_head_evaluation=variant != "lora",
        note="Cached evaluation time is NOT full-input deployment latency.",
    )
    # Deployment head memerlukan backbone asli; memuat ulang sumber bukan memakai cache lookup.
    if variant != "lora":
        source_spec = json.loads(
            Path("configs/rtx5050_efficiency_lora.json").read_text()
        )
        source_spec["model"].update(
            variant="baseline",
            lora_rank=0,
            max_length=4096,
            load_dtype="float32",
            gradient_checkpointing=False,
        )
        source_spec["training"].update(device=device, amp="none")
        source_model, live_batch, _ = construct(source_spec, local_files_only=True)
        deployed = FullHead(source_model.to(device).eval(), model)
    else:
        deployed, live_batch = model, make_batch
    profile = profile_inputs(deployed, live_batch, parts["test"], device=device)
    by_id = {row["id"]: row for row in result["test"]["predictions"]}
    for replay in profile["outputs"]:
        torch.testing.assert_close(
            torch.tensor(replay["logits"]),
            torch.tensor(by_id[replay["id"]]["logits"]),
            atol=1e-4,
            rtol=1e-5,
        )
    result["deployment_profile"] = profile
    atomic_json(target, result)
    del deployed, live_batch
    if variant != "lora":
        del source_model
    del model, make_batch
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return result


# Menjalankan seluruh matriks tanpa memperkecil data dan menyegel pilihan sebelum test.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/full_efficiency_cpu")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--recover-stale-lock", action="store_true")
    arguments = parser.parse_args()
    if arguments.threads < 1:
        parser.error("threads must be positive")
    if arguments.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(arguments.threads)
    root = Path(arguments.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    datasets = dict(sentineg="data/kobest_sentineg", klue="data/klue_nli")
    fitting = {
        name: read_parts(path, ["train", "selection"])
        for name, path in datasets.items()
    }
    # Lock eksklusif mencegah dua proses menulis checkpoint studi yang sama.
    lock = root / "active.lock"
    if lock.exists() and arguments.recover_stale_lock:
        import psutil

        previous_pid = int(lock.read_text())
        if psutil.pid_exists(previous_pid):
            raise RuntimeError(
                "recorded process is still alive; refusing to remove lock"
            )
        lock.unlink()
    try:
        handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(
            "active.lock exists; inspect the recorded PID before recovering a crashed run"
        )
    os.write(handle, str(os.getpid()).encode())
    os.close(handle)
    status = dict(
        status="running",
        pid=os.getpid(),
        started_unix=time.time(),
        device=arguments.device,
        software=dict(torch=str(torch.__version__), python=platform.python_version()),
        note="CPU training may take days or longer. No result is complete until all selected checkpoints and final evaluations finish.",
    )
    atomic_json(root / "status.json", status)
    protocol = dict(
        version="empirical-full-v1",
        datasets={name: manifest(parts) for name, parts in fitting.items()},
        seeds=[42, 43, 44, 45, 46],
        head_rates=[0.0001, 0.0003, 0.001],
        lora_rates=[0.00003, 0.0001, 0.0003],
        epochs=10,
        patience=3,
        methods=["readout", "linear", "adapter", "loreft", "lora"],
        max_length=4096,
        precision="FP32",
        device=arguments.device,
        primary="sentineg adapter minus lora test accuracy",
        operational_margin=-0.02,
    )
    plan = root / "protocol.json"
    if plan.exists() and json.loads(plan.read_text()) != protocol:
        lock.unlink(missing_ok=True)
        status.update(status="failed", error="study protocol changed")
        atomic_json(root / "status.json", status)
        raise ValueError("study protocol changed")
    atomic_json(plan, protocol)
    choices = {}
    try:
        # Seluruh fitting selesai sebelum calibration dan test dibuka oleh evaluator.
        for dataset, parts in fitting.items():
            status.update(phase="feature_cache", dataset=dataset)
            atomic_json(root / "status.json", status)
            build_cache(root / dataset / "fit_cache", parts, device=arguments.device)
            cache = read_cache(root / dataset / "fit_cache", parts)
            choices[dataset] = {}
            for variant in ["linear", "adapter", "loreft", "lora"]:
                rates = (
                    protocol["lora_rates"]
                    if variant == "lora"
                    else protocol["head_rates"]
                )
                trials = []
                for rate in rates:
                    status.update(
                        phase="tuning",
                        dataset=dataset,
                        variant=variant,
                        seed=42,
                        learning_rate=rate,
                    )
                    atomic_json(root / "status.json", status)
                    trials.append(
                        train_trial(
                            root,
                            dataset,
                            parts,
                            variant,
                            42,
                            rate,
                            arguments.device,
                            cache,
                        )
                    )
                best = min(trials, key=lambda row: row["best_selection_nll"])
                rows = [best]
                for seed in protocol["seeds"][1:]:
                    status.update(
                        phase="fitting_selected_rate",
                        seed=seed,
                        learning_rate=best["learning_rate"],
                    )
                    atomic_json(root / "status.json", status)
                    rows.append(
                        train_trial(
                            root,
                            dataset,
                            parts,
                            variant,
                            seed,
                            best["learning_rate"],
                            arguments.device,
                            cache,
                        )
                    )
                choices[dataset][variant] = dict(
                    selected_rate=best["learning_rate"], tuning_trials=trials, runs=rows
                )
                atomic_json(root / "selection_progress.json", choices)
            del cache
            gc.collect()
        sealed = dict(protocol_sha256=checksum(plan), choices=choices)
        seal = root / "selected_models.json"
        if seal.exists() and json.loads(seal.read_text()) != sealed:
            raise ValueError("sealed model selection changed")
        atomic_json(seal, sealed)
        final_results = {}
        for dataset, path in datasets.items():
            status.update(phase="final_evaluation", dataset=dataset)
            atomic_json(root / "status.json", status)
            parts = read_parts(path, ["calibration", "test"])
            for rows in parts.values():
                reject_overlap(rows, manifest(fitting[dataset]))
            build_cache(root / dataset / "final_cache", parts, device=arguments.device)
            cache = read_cache(root / dataset / "fit_cache", fitting[dataset])
            final_cache = read_cache(root / dataset / "final_cache", parts)
            final_results[dataset] = {}
            baseline_dir = root / dataset / "readout"
            baseline_dir.mkdir(exist_ok=True)
            baseline_model = CachedHead(
                ModelConfig(**cache[0]["model_config"]), cache[2], "readout"
            )
            from korean_decision.frozen import save_tensors

            if not (baseline_dir / "best.pt").exists():
                save_tensors(
                    baseline_dir / "best.pt",
                    dict(
                        format_version=4,
                        model=baseline_model.state_dict(),
                        data=manifest(fitting[dataset]),
                    ),
                )
            baseline_choice = dict(
                seed=None,
                directory=str(baseline_dir),
                checkpoint_sha256=checksum(baseline_dir / "best.pt"),
            )
            final_results[dataset]["readout"] = [
                evaluate_selected(
                    root,
                    dataset,
                    parts,
                    "readout",
                    baseline_choice,
                    arguments.device,
                    cache,
                    final_cache,
                )
            ]
            for variant, choice in choices[dataset].items():
                final_results[dataset][variant] = [
                    evaluate_selected(
                        root,
                        dataset,
                        parts,
                        variant,
                        row,
                        arguments.device,
                        cache,
                        final_cache,
                    )
                    for row in choice["runs"]
                ]
            a = [r["test"]["predictions"] for r in final_results[dataset]["lora"]]
            b = [r["test"]["predictions"] for r in final_results[dataset]["adapter"]]
            aligned_ids = [row["id"] for row in parts["test"]]
            if any([r["id"] for r in rows] != aligned_ids for rows in a + b):
                raise ValueError("unaligned final predictions")
            interval = multiseed_cluster_bootstrap(
                parts["test"],
                [[r["prediction"] for r in rows] for rows in a],
                [[r["prediction"] for r in rows] for rows in b],
            )
            atomic_json(root / dataset / "adapter_minus_lora.json", interval)
            atomic_json(root / "final_results.json", final_results)
        status.update(
            status="comparison_completed_on_selected_device",
            finished_unix=time.time(),
            remaining="CPU or selected-device quality and workload timing finished. OS lifetime memory is not isolated phase memory; RTX5050 GPU fit remains unmeasured unless this actually ran there.",
        )
    except BaseException as error:
        status.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error=type(error).__name__ + ": " + str(error),
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        atomic_json(root / "status.json", status)
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
