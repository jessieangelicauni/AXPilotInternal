import copy
import builtins
import io
import os
import json
from pathlib import Path
import pytest
import torch
from transformers import Qwen3Model
from test_qwen import choice_tokenizer, small_qwen_config
from korean_decision import empirical, screening, evaluation
from korean_decision.qwen import QwenBackbone, config_from_qwen
from korean_decision.screening_report import summarize


# Menolak opsi yang dapat mengubah screening menjadi benchmark final atau pencarian hyperparameter.
@pytest.mark.parametrize(
    "key,value",
    [
        ("methods", ["linear", "lora"]),
        ("methods", ["linear", "adapter", "loreft"]),
        ("fractions", [0.1, 0.5, 1.0]),
        ("seeds", [42, 43]),
        ("learning_rate", float("nan")),
        ("precision", "bfloat16"),
        ("epochs", True),
        ("include_test", True),
    ],
)
def test_invalid_screening_config(key, value):
    settings = screening.read_settings()
    settings[key] = value
    with pytest.raises(ValueError):
        screening.validate_settings(settings)


# Menolak partisi tambahan sebelum fungsi cache dipanggil.
def test_reject_heldout_partitions():
    with pytest.raises(ValueError, match="selection only"):
        screening.fitting_only(dict(train=[], selection=[], test=[]))


# Tidak membuat ringkasan dari benchmark final atau screening yang belum selesai.
@pytest.mark.parametrize("status", ["running", "frozen_study_completed"])
def test_reject_non_screening_summary(tmp_path, status):
    (tmp_path / "status.json").write_text(json.dumps(dict(status=status)))
    with pytest.raises(ValueError, match="selection-only"):
        summarize(tmp_path)


# Menjalankan semua 24 kondisi kecil dengan jebakan akses held-out dan fungsi calibration/final.
def test_screening_never_opens_heldout(tmp_path, monkeypatch, choice_tokenizer):
    settings = screening.read_settings()
    settings.update(
        epochs=2,
        patience=2,
        batch_size=4,
        checkpoint_every=1,
        max_length=256,
        cache_batch_size=2,
    )
    config = small_qwen_config()
    initial = copy.deepcopy(Qwen3Model(config).state_dict())
    loads = []

    # Mengganti unduhan dengan sumber kecil tetap; hanya cache fitting yang boleh meminta sumber.
    def fake_load(**kwargs):
        loads.append(1)
        model = Qwen3Model(config)
        model.load_state_dict(initial)
        return QwenBackbone(model, config_from_qwen(config, 256)), choice_tokenizer

    monkeypatch.setattr(empirical, "load_qwen3", fake_load)
    datasets = {}
    for name in ["first", "second"]:
        folder = tmp_path / "data" / name
        folder.mkdir(parents=True)
        datasets[name] = folder
        for split in ["train", "selection"]:
            count = 12 if split == "train" else 4
            rows = [
                dict(
                    id=f"{name}-{split}-{i}",
                    group_id=f"{name}-{split}-{i}",
                    source=name,
                    split=split,
                    state=f"{name} {split} hello {i}",
                    question="good?",
                    options=["yes", "no"],
                    target=i % 2,
                )
                for i in range(count)
            ]
            (folder / f"{split}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows)
            )
        for split in ["calibration", "test"]:
            (folder / f"{split}.jsonl").write_text(
                "INVALID HELDOUT: must never be opened"
            )
    actual_open = Path.open
    actual_builtin = builtins.open
    actual_io = io.open
    opened = []

    # Memeriksa nama file pada ketiga jalur pembukaan berkas, termasuk open biasa.
    def check_path(file):
        if isinstance(file, (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(file))
            if (
                path.name in {"calibration.jsonl", "test.jsonl"}
                or "final_cache" in path.parts
            ):
                pytest.fail("screening attempted held-out access: " + str(path))
            opened.append(path.name)

    # Menjaga akses pathlib yang digunakan read_records dan read_text.
    def guarded_open(path, *args, **kwargs):
        check_path(path)
        return actual_open(path, *args, **kwargs)

    # Menjaga pembukaan file langsung melalui builtins.open.
    def guarded_builtin(file, *args, **kwargs):
        check_path(file)
        return actual_builtin(file, *args, **kwargs)

    # Menjaga pembukaan file melalui io.open yang juga dapat dipakai pathlib.
    def guarded_io(file, *args, **kwargs):
        check_path(file)
        return actual_io(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(builtins, "open", guarded_builtin)
    monkeypatch.setattr(io, "open", guarded_io)

    # Menjadikan temperature fitting dan evaluator final sebagai kesalahan jika sampai dipanggil.
    def forbidden(*args, **kwargs):
        pytest.fail("screening called a calibration or final evaluator")

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_efficiency_study as benchmark

    monkeypatch.setattr(evaluation, "fit_temperature", forbidden)
    monkeypatch.setattr(empirical, "fit_temperature", forbidden)
    monkeypatch.setattr(benchmark, "fit_temperature", forbidden)
    monkeypatch.setattr(benchmark, "evaluate_selected", forbidden)
    monkeypatch.setattr(benchmark, "run_study", forbidden)
    output = tmp_path / "screening"
    status = screening.run_screening(output, datasets, settings, "cpu")
    assert status["status"] == "screening_completed"
    assert status["completed_trials"] == 24
    assert status["test_read"] is False and status["calibration_read"] is False
    assert len(loads) == 2
    assert not (output / "selected_models.json").exists()
    assert not (output / "final_results.json").exists()
    assert not list(output.glob("*/final_cache"))
    records = json.loads((output / "screening_results.json").read_text())["records"]
    assert all(
        r["backbone_trainable_parameters"] == 0 and r["raw_selection"]["count"] == 4
        for r in records
    )
    rows = summarize(output)
    assert len(rows) == 8
    assert all(r["metric_scope"] == "selection_only_uncalibrated" for r in rows)
    pairs = json.loads((output / "SELECTION_PAIRED_DIFFERENCES.json").read_text())[
        "comparisons"
    ]
    assert len(pairs) == 4
    assert all(
        r["positive_seeds"] + r["tied_seeds"] + r["negative_seeds"] == 3 for r in pairs
    )
    points = list(output.glob("*/fraction_*/*/lr_*/best.pt"))
    assert len(points) == 24
    before = {str(path): path.stat().st_mtime_ns for path in points}
    screening.run_screening(output, datasets, settings, "cpu")
    assert len(loads) == 2
    assert before == {str(path): path.stat().st_mtime_ns for path in points}
    summarize(output)
    assert "test.jsonl" not in opened and "calibration.jsonl" not in opened
    changed = copy.deepcopy(settings)
    changed["learning_rate"] = 0.0003
    with pytest.raises(ValueError, match="protocol"):
        screening.run_screening(output, datasets, changed, "cpu")
    other = tmp_path / "benchmark"
    other.mkdir()
    (other / "protocol.json").write_text(json.dumps(dict(mode="final_benchmark")))
    with pytest.raises(ValueError, match="protocol"):
        screening.run_screening(other, datasets, settings, "cpu")
    first = Path(records[0]["selection_report"])
    report = json.loads(first.read_text())
    report["temperature_fitted"] = True
    first.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="changed"):
        summarize(output)
