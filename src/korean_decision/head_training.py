"""Shared small-head fitting; no source-backbone training or final evaluation."""

from dataclasses import asdict
import gc
import json
from pathlib import Path
import time
import torch
from .config import ModelConfig
from .empirical import CachedHead, cached_batch, checksum, identity, memory_report
from .records import manifest
from .subsets import fraction_name
from .training import Trainer, TrainConfig, atomic_json, seed_everything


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
    settings = settings or json.loads(
        Path("configs/frozen_study.json").read_text(encoding="utf-8-sig")
    )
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
        study=settings["version"],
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
