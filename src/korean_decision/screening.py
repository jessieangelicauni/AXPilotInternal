"""Train/selection-only screening. No calibration fitting or test evaluation."""

import gc
import json
import math
import os
from pathlib import Path
import platform
import time
import traceback
import torch
from .config import ModelConfig
from .empirical import (
    build_cache,
    read_cache,
    CachedHead,
    cached_batch,
    checksum,
    identity,
    score,
    memory_report,
)
from .head_training import train_trial, cache_identity
from .records import read_records, manifest
from .subsets import nested_subsets, fraction_name, subset_info
from .training import atomic_json, load_checkpoint, predict


# Menolak konfigurasi yang menambah metode, split, atau tuning di luar screening yang disepakati.
def validate_settings(settings):
    expected = {
        "version",
        "fractions",
        "seeds",
        "methods",
        "learning_rate",
        "epochs",
        "patience",
        "batch_size",
        "checkpoint_every",
        "max_length",
        "cache_batch_size",
        "precision",
    }
    if (
        not isinstance(settings, dict)
        or set(settings) != expected
        or settings["version"] != "screening-v1"
    ):
        raise ValueError("invalid screening configuration or unknown option")
    if settings["fractions"] != [0.1, 1.0] or any(
        type(x) not in (int, float) for x in settings["fractions"]
    ):
        raise ValueError("screening requires 10% and 100% training")
    if settings["seeds"] != [42, 43, 44] or any(
        type(x) is not int for x in settings["seeds"]
    ):
        raise ValueError("screening requires seeds 42,43,44")
    if settings["methods"] != ["linear", "adapter"]:
        raise ValueError("screening only compares linear and adapter")
    for key in [
        "epochs",
        "patience",
        "batch_size",
        "checkpoint_every",
        "max_length",
        "cache_batch_size",
    ]:
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError("positive integer required: " + key)
    rate = settings["learning_rate"]
    if (
        type(rate) not in (int, float)
        or not math.isfinite(rate)
        or rate <= 0
        or settings["precision"] != "float32"
    ):
        raise ValueError("positive fixed learning rate and FP32 required")
    return json.loads(json.dumps(settings, allow_nan=False))


# Membaca konfigurasi screening tanpa memakai konfigurasi benchmark final.
def read_settings(path="configs/screening.json"):
    return validate_settings(json.loads(Path(path).read_text(encoding="utf-8-sig")))


# Membuka hanya dua nama berkas yang diizinkan; tidak menerima nama split dari konfigurasi.
def read_fitting_parts(folder):
    parts = {
        split: read_records(Path(folder) / f"{split}.jsonl", split=split)
        for split in ("train", "selection")
    }
    manifest(parts)
    return parts


# Memeriksa batas split sebelum cache atau fitting dipanggil.
def fitting_only(parts):
    if set(parts) != {"train", "selection"}:
        raise ValueError("screening accepts train and selection only")
    return manifest(parts)


# Mencatat seluruh wall time sesi cache dan allocator GPU; bukan hanya forward model.
def cache_with_cost(folder, parts, settings, device):
    fitting_only(parts)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ledger = folder / "screening_cache_sessions.json"
    sessions = json.loads(ledger.read_text()) if ledger.exists() else []
    segment = dict(status="running", started_unix=time.time(), wall_seconds=None)
    sessions.append(segment)
    atomic_json(ledger, sessions)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        index = build_cache(
            folder,
            parts,
            device=device,
            max_length=settings["max_length"],
            batch_size=settings["cache_batch_size"],
        )
        segment["status"] = "completed"
    except BaseException as error:
        segment.update(
            status="failed_or_interrupted",
            error=type(error).__name__ + ": " + str(error),
        )
        raise
    finally:
        if device == "cuda":
            torch.cuda.synchronize()
        segment.update(
            wall_seconds=time.perf_counter() - started, memory=memory_report()
        )
        if device == "cuda":
            segment["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            segment["gpu_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        atomic_json(ledger, sessions)
    return index


# Memulihkan head terbaik lalu mengukur selection tanpa temperature fitting atau data lain.
def evaluate_selection(selected, parts, cache, device, batch_size):
    fitting_only(parts)
    path = Path(selected["directory"]) / "best.pt"
    if checksum(path) != selected["checkpoint_sha256"]:
        raise ValueError("selected screening checkpoint changed")
    index, table, weights = cache
    selection_data = manifest({"selection": parts["selection"]})
    report_id = identity(
        dict(
            checkpoint=selected["checkpoint_sha256"],
            cache=cache_identity(index),
            selection=selection_data,
            scope="screening_selection_only",
        )
    )
    output = path.parent / "selection_report.json"
    if output.exists():
        previous = json.loads(output.read_text())
        if (
            previous.get("report_id") != report_id
            or previous.get("scope") != "screening_selection_only"
            or previous.get("temperature_fitted") is not False
            or previous.get("calibration_read") is not False
            or previous.get("test_read") is not False
        ):
            raise ValueError("saved selection report identity differs")
        return previous
    checkpoint = load_checkpoint(path)
    if (
        checkpoint["experiment"]["study"] != "screening-v1"
        or checkpoint["experiment"]["cache_id"] != cache_identity(index)
        or checkpoint["data"] != selected["fit_data"]
    ):
        raise ValueError("checkpoint does not belong to this screening")
    model = CachedHead(
        ModelConfig(**index["model_config"]), weights, selected["variant"]
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    if model.temperature.item() != 1.0:
        raise ValueError("screening must use raw unscaled logits")

    # Mengambil fitur berdasarkan ID, tanpa memasukkan target sebagai input head.
    def make_batch(rows):
        return cached_batch(rows, table, len(weights))

    started = time.perf_counter()
    predictions = predict(
        model, parts["selection"], make_batch, device=device, batch_size=batch_size
    )
    result = dict(
        report_id=report_id,
        scope="screening_selection_only",
        temperature_fitted=False,
        calibration_read=False,
        test_read=False,
        checkpoint_sha256=selected["checkpoint_sha256"],
        data=selection_data,
        raw_selection=score(
            [row["logits"] for row in predictions],
            [row["target"] for row in predictions],
        ),
        cached_selection_seconds=time.perf_counter() - started,
        predictions=predictions,
        note="Selection chose the checkpoint; raw ECE/Brier are diagnostic, not independent calibration results or deployment latency.",
    )
    atomic_json(output, result)
    del model, make_batch
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return result


# Menjalankan screening yang berhenti setelah selection dan tidak membuka evaluator benchmark final.
def run_screening(root, datasets, settings, device, *, recover=False):
    settings = validate_settings(settings)
    if device not in ("cpu", "cuda") or (
        device == "cuda" and not torch.cuda.is_available()
    ):
        raise RuntimeError("requested screening device unavailable")
    if not datasets:
        raise ValueError("at least one dataset required")
    fitting = {name: read_fitting_parts(folder) for name, folder in datasets.items()}
    protocol = dict(
        mode="screening_selection_only",
        settings=settings,
        device=device,
        datasets={name: fitting_only(parts) for name, parts in fitting.items()},
        planned_trials=len(datasets)
        * len(settings["methods"])
        * len(settings["fractions"])
        * len(settings["seeds"]),
        allowed_splits=["train", "selection"],
        temperature_fitting=False,
        note="Fixed learning rate; no search or automatic gate to publication. Full selection label overhead is outside training fractions.",
    )
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    plan = root / "protocol.json"
    if plan.exists() and json.loads(plan.read_text()) != protocol:
        raise ValueError("screening protocol differs; use a separate directory")
    if not plan.exists() and any(root.iterdir()):
        raise FileExistsError("use an empty screening directory")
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
        mode="screening_selection_only",
        pid=os.getpid(),
        started_unix=time.time(),
        device=device,
        planned_trials=protocol["planned_trials"],
        calibration_read=False,
        test_read=False,
        software=dict(torch=str(torch.__version__), python=platform.python_version()),
    )
    records = []
    try:
        atomic_json(plan, protocol)
        atomic_json(root / "status.json", status)
        for dataset, parts in fitting.items():
            status.update(phase="feature_cache", dataset=dataset)
            atomic_json(root / "status.json", status)
            cache_with_cost(root / dataset / "fit_cache", parts, settings, device)
            cache = read_cache(root / dataset / "fit_cache", parts)
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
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
            for fraction in settings["fractions"]:
                for seed in settings["seeds"]:
                    for method in settings["methods"]:
                        status.update(
                            phase="head_training",
                            fraction=fraction,
                            seed=seed,
                            method=method,
                        )
                        atomic_json(root / "status.json", status)
                        selected = train_trial(
                            root,
                            dataset,
                            dict(
                                train=subsets[seed][fraction],
                                selection=parts["selection"],
                            ),
                            method,
                            seed,
                            settings["learning_rate"],
                            device,
                            cache,
                            fraction=fraction,
                            settings=settings,
                        )
                        measured = evaluate_selection(
                            selected, parts, cache, device, settings["batch_size"]
                        )
                        run_report = json.loads(
                            (
                                Path(selected["directory"]) / "run_report.json"
                            ).read_text()
                        )
                        record = dict(
                            dataset=dataset,
                            method=method,
                            fraction=fraction,
                            seed=seed,
                            training_examples=len(subsets[seed][fraction]),
                            selection_examples=len(parts["selection"]),
                            checkpoint_sha256=selected["checkpoint_sha256"],
                            head_parameters=selected["trainable_parameters"],
                            backbone_trainable_parameters=0,
                            head_session_seconds=selected[
                                "total_recorded_session_seconds"
                            ],
                            cached_selection_seconds=measured[
                                "cached_selection_seconds"
                            ],
                            raw_selection=measured["raw_selection"],
                            selection_report=str(
                                Path(selected["directory"]) / "selection_report.json"
                            ),
                            memory=selected["memory"],
                            gpu_peak_allocated_bytes=run_report.get(
                                "peak_allocated_bytes"
                            ),
                            gpu_peak_reserved_bytes=run_report.get(
                                "peak_reserved_bytes"
                            ),
                            scope="screening_selection_only",
                        )
                        records.append(record)
                        atomic_json(
                            root / "screening_results.json",
                            dict(scope="screening_selection_only", records=records),
                        )
            del cache
            gc.collect()
        status.update(
            status="screening_completed",
            finished_unix=time.time(),
            completed_trials=len(records),
            note="Selection-only diagnostic. No temperature fitting, calibration/test access, final-model seal or confirmatory inference.",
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
