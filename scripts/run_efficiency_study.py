"""Frozen Qwen data-size study. Only small heads are trained; no LoRA fitting."""

import argparse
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
    checksum,
    identity,
    score,
    memory_report,
    FullHead,
    profile_inputs,
)
from korean_decision.evaluation import fit_temperature, multiseed_cluster_bootstrap
from korean_decision.frozen import save_tensors
from korean_decision.prompts import tokenize_choices
from korean_decision.qwen import (
    load_qwen3,
    QwenDecisionModel,
    QWEN_CHECKPOINT,
    QWEN_REVISION,
)
from korean_decision.records import read_records, manifest, reject_overlap
from korean_decision.subsets import nested_subsets, fraction_name, subset_info
from korean_decision.training import (
    Trainer,
    TrainConfig,
    atomic_json,
    load_checkpoint,
    predict,
    seed_everything,
)


# Membaca partisi tanpa memilih label atau baris test untuk tuning.
def read_parts(folder, names):
    parts = {
        name: read_records(Path(folder) / f"{name}.jsonl", split=name) for name in names
    }
    manifest(parts)
    return parts


# Memeriksa konfigurasi supaya metode utama tidak dapat berubah menjadi training LoRA.
def read_settings(path="configs/frozen_study.json"):
    settings = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    expected = {
        "version",
        "fractions",
        "seeds",
        "methods",
        "learning_rates",
        "epochs",
        "patience",
        "batch_size",
        "checkpoint_every",
        "max_length",
        "cache_batch_size",
        "precision",
        "profile_warmup",
        "profile_repeats",
        "bootstrap_replicates",
    }
    if set(settings) != expected or settings["version"] != "frozen-data-v1":
        raise ValueError("unknown frozen-study configuration")
    if (
        not settings["methods"]
        or len(set(settings["methods"])) != len(settings["methods"])
        or set(settings["methods"]) - {"linear", "adapter", "loreft"}
    ):
        raise ValueError("only frozen-feature heads are allowed")
    if not {"linear", "adapter"} <= set(settings["methods"]):
        raise ValueError("linear and adapter are required for the primary comparison")
    if (
        len(settings["seeds"]) < 2
        or len(set(settings["seeds"])) != len(settings["seeds"])
        or any(type(seed) is not int or seed < 0 for seed in settings["seeds"])
    ):
        raise ValueError("at least two distinct seeds required")
    fractions = settings["fractions"]
    if (
        not fractions
        or fractions != sorted(set(fractions))
        or fractions[-1] != 1
        or any(
            type(value) not in (int, float) or not 0 < value <= 1 for value in fractions
        )
    ):
        raise ValueError("invalid training fractions")
    for key in [
        "epochs",
        "patience",
        "batch_size",
        "checkpoint_every",
        "max_length",
        "cache_batch_size",
        "profile_warmup",
        "profile_repeats",
        "bootstrap_replicates",
    ]:
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError("positive integer required: " + key)
    import math

    if (
        not settings["learning_rates"]
        or len(set(settings["learning_rates"])) != len(settings["learning_rates"])
        or any(
            type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0
            for rate in settings["learning_rates"]
        )
    ):
        raise ValueError("invalid learning rates")
    if settings["precision"] != "float32" or settings["bootstrap_replicates"] < 100:
        raise ValueError("FP32 and at least 100 bootstrap replicates required")
    return settings


# Menghitung jumlah trial unik termasuk tuning tambahan yang bukan lima run final.
def planned_trials(settings, datasets):
    final = len(settings["fractions"]) * len(settings["seeds"])
    extra = len(settings["learning_rates"]) - 1
    return datasets * len(settings["methods"]) * (final + extra)


# Mengikat checkpoint pada cache sumber tanpa memasukkan angka timing yang dapat bertambah saat resume.
def cache_identity(index):
    return identity(
        dict(
            source_id=index["source_id"],
            chunks=index["chunks"],
            answer_weights_sha256=index["answer_weights_sha256"],
        )
    )


# Melatih satu head pada subset yang ditetapkan dengan early stopping, checkpoint, dan resume.
def train_trial(
    root,
    dataset,
    parts,
    variant,
    seed,
    rate,
    device,
    cache,
    *,
    fraction=1.0,
    settings=None,
    stop_after_steps=None,
):
    settings = settings or read_settings()
    if variant not in {"linear", "adapter", "loreft"}:
        raise ValueError("backbone adaptation is excluded from this study")
    index, table, weights = cache
    source_data = index["source"]["data"]
    if not {row["id"] for row in parts["train"]} <= set(source_data["train"]["ids"]):
        raise ValueError("training subset is outside the cached training partition")
    if (
        manifest({"selection": parts["selection"]})["selection"]
        != source_data["selection"]
    ):
        raise ValueError("selection must remain fixed across data fractions")
    config = TrainConfig(
        epochs=settings["epochs"],
        batch_size=settings["batch_size"],
        accumulation=1,
        learning_rate=rate,
        patience=settings["patience"],
        checkpoint_every=settings["checkpoint_every"],
        seed=seed,
        device=device,
        amp="none",
    )
    experiment = dict(
        study="frozen-data-v1",
        variant=variant,
        fraction=fraction,
        cache_id=cache_identity(index),
        base_parameters=index["parameters"],
        source_id=index["source_id"],
        backbone_trainable_parameters=0,
    )
    trial_id = identity(
        dict(experiment=experiment, training=asdict(config), data=manifest(parts))
    )
    directory = (
        Path(root)
        / dataset
        / fraction_name(fraction)
        / variant
        / f"lr_{rate:g}_seed_{seed}"
    )
    directory.mkdir(parents=True, exist_ok=True)
    outcome = directory / "outcome.json"
    if outcome.exists():
        saved = json.loads(outcome.read_text())
        if saved["trial_id"] != trial_id:
            raise ValueError("trial data or configuration changed")
        if saved["status"] == "completed":
            if checksum(directory / "best.pt") != saved["checkpoint_sha256"]:
                raise ValueError("completed head checkpoint changed")
            return saved
    started = time.perf_counter()
    seed_everything(seed)
    model = CachedHead(ModelConfig(**index["model_config"]), weights, variant)

    # Membaca fitur berdasarkan ID saja; target hanya dipakai pada loss Trainer.
    def make_batch(rows):
        return cached_batch(rows, table, len(weights))

    trainer = Trainer(
        model,
        make_batch,
        parts["train"],
        parts["selection"],
        config,
        directory,
        experiment=experiment,
    )
    points = [
        path
        for path in [directory / "last.pt", directory / "partial.pt"]
        if path.exists()
    ]
    resume = max(points, key=lambda path: path.stat().st_mtime_ns) if points else None
    sessions_path = directory / "sessions.json"
    sessions = json.loads(sessions_path.read_text()) if sessions_path.exists() else []
    try:
        report = trainer.fit(resume=resume, stop_after_steps=stop_after_steps)
    except BaseException as error:
        sessions.append(
            dict(
                status="failed_or_interrupted",
                seconds=time.perf_counter() - started,
                error=type(error).__name__ + ": " + str(error),
                memory=memory_report(),
            )
        )
        atomic_json(sessions_path, sessions)
        raise
    sessions.append(
        dict(
            status=report["status"],
            seconds=time.perf_counter() - started,
            memory=memory_report(),
        )
    )
    atomic_json(sessions_path, sessions)
    best = directory / "best.pt"
    result = dict(
        status=report["status"],
        trial_id=trial_id,
        fraction=fraction,
        variant=variant,
        seed=seed,
        learning_rate=rate,
        directory=str(directory),
        cache_id=cache_identity(index),
        best_selection_nll=report["best_selection_nll"],
        fit_data=manifest(parts),
        checkpoint_sha256=checksum(best) if best.exists() else None,
        total_recorded_session_seconds=sum(row["seconds"] for row in sessions),
        trainable_parameters=report["trainable_parameters"],
        backbone_trainable_parameters=0,
        total_deployment_parameters=index["parameters"] + report["parameters"],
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
        f"{dataset}/{fraction_name(fraction)}/{variant} seed={seed} lr={rate:g}: {report['status']}",
        flush=True,
    )
    return result


# Membuat sumber asli tanpa menyisipkan satu pun modul LoRA atau melatih backbone.
def make_source(settings, device):
    encoder, tokenizer = load_qwen3(
        local_files_only=True,
        max_length=settings["max_length"],
        load_dtype="float32",
        gradient_checkpointing=False,
    )
    source = (
        QwenDecisionModel(encoder, variant="baseline", lora_rank=0).to(device).eval()
    )
    if any(parameter.requires_grad for parameter in source.parameters()):
        raise RuntimeError("source backbone must be completely frozen")

    # Mengubah teks baru menjadi prompt lengkap tanpa target jawaban.
    def make_batch(rows):
        return tokenize_choices(
            tokenizer,
            [row["state"] for row in rows],
            [row["question"] for row in rows],
            [row["options"] for row in rows],
            max_length=settings["max_length"],
        )

    return source, make_batch


# Memasang head terpilih untuk calibration/test, tanpa memilih ulang model dari kedua split tersebut.
def evaluate_selected(
    root,
    dataset,
    parts,
    variant,
    selected,
    device,
    fit_cache,
    final_cache,
    *,
    settings=None,
    profile=True,
):
    settings = settings or read_settings()
    index, _, weights = fit_cache
    _, table, final_weights = final_cache
    torch.testing.assert_close(weights, final_weights, rtol=0, atol=0)
    if set(parts) != {"calibration", "test"}:
        raise ValueError("only final calibration and test partitions allowed")
    for rows in parts.values():
        reject_overlap(rows, index["source"]["data"])
    final_data = manifest(parts)
    if variant == "readout":
        checkpoint_id = None
        fraction, seed = None, None
        target = Path(root) / dataset / "final" / "readout.json"
    else:
        if variant not in {"linear", "adapter", "loreft"}:
            raise ValueError("only frozen-feature heads allowed")
        checkpoint_path = Path(selected["directory"]) / "best.pt"
        checkpoint_id = checksum(checkpoint_path)
        if checkpoint_id != selected["checkpoint_sha256"]:
            raise ValueError("selected head changed")
        fraction, seed = selected["fraction"], selected["seed"]
        target = (
            Path(root)
            / dataset
            / "final"
            / fraction_name(fraction)
            / variant
            / f"seed_{seed}.json"
        )
    evaluation_id = identity(
        dict(
            checkpoint=checkpoint_id,
            cache=cache_identity(index),
            final_cache=cache_identity(final_cache[0]),
            data=final_data,
            variant=variant,
        )
    )
    if target.exists():
        saved = json.loads(target.read_text())
        if saved["evaluation_id"] != evaluation_id:
            raise ValueError("saved evaluation belongs to different data or model")
        if not profile or "deployment_profile" in saved:
            return saved
    model = (
        CachedHead(ModelConfig(**index["model_config"]), weights, variant)
        .to(device)
        .eval()
    )
    if variant != "readout":
        checkpoint = load_checkpoint(checkpoint_path)
        if checkpoint["experiment"]["cache_id"] != cache_identity(index):
            raise ValueError("checkpoint belongs to a different frozen source")
        model.load_state_dict(checkpoint["model"], strict=True)

    # Mengambil fitur final dari cache yang terpisah dari fitting.
    def make_batch(rows):
        return cached_batch(rows, table, len(weights))

    started = time.perf_counter()
    reports = {}
    for split in ["calibration", "test"]:
        predictions = predict(
            model,
            parts[split],
            make_batch,
            device=device,
            batch_size=settings["batch_size"],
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
        evaluation_id=evaluation_id,
        variant=variant,
        fraction=fraction,
        seed=seed,
        checkpoint_sha256=checkpoint_id,
        temperature=temperature,
        final_data=final_data,
        calibration=reports["calibration"],
        test=reports["test"],
        cached_evaluation_seconds=time.perf_counter() - started,
        note="Cached evaluation time is not full-input deployment latency.",
    )
    if profile:
        source, live_batch = make_source(settings, device)
        deployed = FullHead(source, model).eval()
        measured = profile_inputs(
            deployed,
            live_batch,
            parts["test"],
            device=device,
            warmup=settings["profile_warmup"],
            repeats=settings["profile_repeats"],
        )
        by_id = {row["id"]: row for row in result["test"]["predictions"]}
        for row in measured["outputs"]:
            torch.testing.assert_close(
                torch.tensor(row["logits"]),
                torch.tensor(by_id[row["id"]]["logits"]),
                atol=1e-4,
                rtol=1e-5,
            )
        result["deployment_profile"] = measured
        del source, live_batch, deployed
    atomic_json(target, result)
    del model, make_batch
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return result


# Menjalankan matriks frozen-head dengan pilihan learning rate dari fraction terkecil saja.
def run_study(root, datasets, settings, device, *, recover=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    fitting = {
        name: read_parts(path, ["train", "selection"])
        for name, path in datasets.items()
    }
    protocol = dict(
        settings=settings,
        datasets={name: manifest(parts) for name, parts in fitting.items()},
        device=device,
        backbone=dict(
            checkpoint=QWEN_CHECKPOINT, revision=QWEN_REVISION, trainable_parameters=0
        ),
        primary=dict(
            dataset="sentineg" if "sentineg" in datasets else next(iter(datasets)),
            comparison="adapter minus linear",
            metric="test_accuracy",
            nominal_fraction=settings["fractions"][0],
        ),
        tuning="smallest training fraction, first seed; fixed full selection; frozen rate for all other fractions/seeds",
        planned_unique_training_trials=planned_trials(settings, len(datasets)),
    )
    plan = root / "protocol.json"
    if plan.exists() and json.loads(plan.read_text()) != protocol:
        raise ValueError("use a new directory: study protocol or data changed")
    lock = root / "active.lock"
    if lock.exists() and recover:
        import psutil

        if psutil.pid_exists(int(lock.read_text())):
            raise RuntimeError("recorded process still alive")
        lock.unlink()
    handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(handle, str(os.getpid()).encode())
    os.close(handle)
    status = dict(
        status="running",
        pid=os.getpid(),
        started_unix=time.time(),
        device=device,
        planned_trials=protocol["planned_unique_training_trials"],
        software=dict(torch=str(torch.__version__), python=platform.python_version()),
    )
    atomic_json(root / "status.json", status)
    choices = {}
    try:
        atomic_json(plan, protocol)
        for dataset, parts in fitting.items():
            status.update(phase="feature_cache", dataset=dataset)
            atomic_json(root / "status.json", status)
            build_cache(
                root / dataset / "fit_cache",
                parts,
                device=device,
                max_length=settings["max_length"],
                batch_size=settings["cache_batch_size"],
            )
            cache = read_cache(root / dataset / "fit_cache", parts)
            subsets = {
                seed: nested_subsets(parts["train"], settings["fractions"], seed)
                for seed in settings["seeds"]
            }
            for seed, fractions in subsets.items():
                for fraction, rows in fractions.items():
                    atomic_json(
                        root
                        / dataset
                        / "subsets"
                        / f"seed_{seed}"
                        / (fraction_name(fraction) + ".json"),
                        dict(
                            nominal_fraction=fraction,
                            **subset_info(rows, len(parts["train"])),
                            data=manifest({"train": rows}),
                        ),
                    )
            first_seed, smallest = settings["seeds"][0], settings["fractions"][0]
            choices[dataset] = {}
            for variant in settings["methods"]:
                trials = []
                for rate in settings["learning_rates"]:
                    status.update(
                        phase="tuning_smallest_fraction",
                        variant=variant,
                        fraction=smallest,
                        seed=first_seed,
                        rate=rate,
                    )
                    atomic_json(root / "status.json", status)
                    trials.append(
                        train_trial(
                            root,
                            dataset,
                            dict(
                                train=subsets[first_seed][smallest],
                                selection=parts["selection"],
                            ),
                            variant,
                            first_seed,
                            rate,
                            device,
                            cache,
                            fraction=smallest,
                            settings=settings,
                        )
                    )
                best = min(trials, key=lambda row: row["best_selection_nll"])
                selected = []
                for fraction in settings["fractions"]:
                    for seed in settings["seeds"]:
                        status.update(
                            phase="head_fitting",
                            fraction=fraction,
                            seed=seed,
                            rate=best["learning_rate"],
                        )
                        atomic_json(root / "status.json", status)
                        selected.append(
                            train_trial(
                                root,
                                dataset,
                                dict(
                                    train=subsets[seed][fraction],
                                    selection=parts["selection"],
                                ),
                                variant,
                                seed,
                                best["learning_rate"],
                                device,
                                cache,
                                fraction=fraction,
                                settings=settings,
                            )
                        )
                choices[dataset][variant] = dict(
                    learning_rate=best["learning_rate"],
                    tuning_trials=trials,
                    runs=selected,
                )
                atomic_json(root / "selection_progress.json", choices)
            del cache
            gc.collect()
        sealed = dict(protocol_sha256=checksum(plan), choices=choices)
        seal_path = root / "selected_models.json"
        if seal_path.exists() and json.loads(seal_path.read_text()) != sealed:
            raise ValueError("sealed choices changed")
        atomic_json(seal_path, sealed)
        results = {}
        for dataset, path in datasets.items():
            status.update(phase="final_evaluation", dataset=dataset)
            atomic_json(root / "status.json", status)
            final_parts = read_parts(path, ["calibration", "test"])
            for rows in final_parts.values():
                reject_overlap(rows, manifest(fitting[dataset]))
            build_cache(
                root / dataset / "final_cache",
                final_parts,
                device=device,
                max_length=settings["max_length"],
                batch_size=settings["cache_batch_size"],
            )
            fit_cache = read_cache(root / dataset / "fit_cache", fitting[dataset])
            final_cache = read_cache(root / dataset / "final_cache", final_parts)
            results[dataset] = dict(
                readout=[
                    evaluate_selected(
                        root,
                        dataset,
                        final_parts,
                        "readout",
                        None,
                        device,
                        fit_cache,
                        final_cache,
                        settings=settings,
                    )
                ]
            )
            for variant, choice in choices[dataset].items():
                results[dataset][variant] = []
                for selected in choice["runs"]:
                    measured = (
                        selected["fraction"] == 1
                        and selected["seed"] == settings["seeds"][0]
                    )
                    results[dataset][variant].append(
                        evaluate_selected(
                            root,
                            dataset,
                            final_parts,
                            variant,
                            selected,
                            device,
                            fit_cache,
                            final_cache,
                            settings=settings,
                            profile=measured,
                        )
                    )
                atomic_json(root / "final_results.json", results)
            intervals = {}
            for fraction in settings["fractions"]:
                a = [
                    row
                    for row in results[dataset]["linear"]
                    if row["fraction"] == fraction
                ]
                b = [
                    row
                    for row in results[dataset]["adapter"]
                    if row["fraction"] == fraction
                ]
                for rows in a + b:
                    if [row["id"] for row in rows["test"]["predictions"]] != [
                        row["id"] for row in final_parts["test"]
                    ]:
                        raise ValueError("test predictions are not aligned")
                intervals[fraction_name(fraction)] = multiseed_cluster_bootstrap(
                    final_parts["test"],
                    [
                        [r["prediction"] for r in row["test"]["predictions"]]
                        for row in a
                    ],
                    [
                        [r["prediction"] for r in row["test"]["predictions"]]
                        for row in b
                    ],
                    replicates=settings["bootstrap_replicates"],
                )
            atomic_json(root / dataset / "adapter_minus_linear.json", intervals)
            del fit_cache, final_cache
            gc.collect()
        atomic_json(root / "final_results.json", results)
        status.update(
            status="frozen_study_completed",
            finished_unix=time.time(),
            limitation="Completed on recorded device only; runtime target and GPU fit are not guaranteed. Fixed selection/calibration labels are outside the training fraction budget.",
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
    return status


# Membuka CLI studi aktif dengan folder baru agar tidak melanjutkan benchmark LoRA yang dihentikan.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/frozen_data_cpu")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--config", default="configs/frozen_study.json")
    parser.add_argument("--recover-stale-lock", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no implicit fallback")
    torch.set_num_threads(args.threads)
    settings = read_settings(args.config)
    run_study(
        args.run_dir,
        dict(sentineg="data/kobest_sentineg", klue="data/klue_nli"),
        settings,
        args.device,
        recover=args.recover_stale_lock,
    )


if __name__ == "__main__":
    main()
