import copy
import json
import math
from pathlib import Path
import pytest
import torch
from test_qwen import choice_tokenizer, small_qwen_config
from transformers import Qwen3Model
from korean_decision import empirical
from korean_decision.qwen import QwenBackbone, config_from_qwen
from korean_decision.subsets import nested_subsets


# Membuat grup campuran seperti premise NLI yang memiliki beberapa hypothesis dan label.
def sample_rows():
    result = []
    for group in range(30):
        for item in range(1 + group % 3):
            result.append(
                dict(
                    id=f"row-{group}-{item}",
                    group_id=f"group-{group}",
                    source="unit",
                    split="train",
                    state=f"premise {group}",
                    question=f"question {item}",
                    options=["a", "b", "c"],
                    target=(group + item) % 3,
                )
            )
    return result


# Memastikan subset deterministik, menjaga semua anggota grup, bertingkat, dan mencapai seluruh data.
def test_nested_groups_and_classes():
    rows = sample_rows()
    fractions = [0.1, 0.25, 0.5, 1.0]
    first = nested_subsets(rows, fractions, 42)
    assert first == nested_subsets(rows, fractions, 42)
    previous = set()
    for fraction, selected in first.items():
        ids = {row["id"] for row in selected}
        groups = {row["group_id"] for row in selected}
        assert previous <= ids
        assert len(selected) >= math.ceil(len(rows) * fraction)
        assert {row["target"] for row in selected} == {0, 1, 2}
        assert ids == {row["id"] for row in rows if row["group_id"] in groups}
        previous = ids
    assert previous == {row["id"] for row in rows}
    assert first[0.25] != nested_subsets(rows, fractions, 43)[0.25]
    assert first[1.0] == nested_subsets(rows, fractions, 43)[1.0]


# Menolak subset dari test dan persentase yang tidak lengkap atau tidak valid.
@pytest.mark.parametrize(
    "fractions", [[0.5, 0.25, 1.0], [0.1, 0.1, 1.0], [0.1, 0.5], [0, 1.0], [True, 1.0]]
)
def test_bad_fractions(fractions):
    with pytest.raises(ValueError):
        nested_subsets(sample_rows(), fractions, 42)


# Menjaga label test agar tidak pernah masuk fungsi pembuat subset training.
def test_reject_nontraining_rows():
    rows = sample_rows()
    rows[0]["split"] = "test"
    with pytest.raises(ValueError, match="training"):
        nested_subsets(rows, [0.1, 1.0], 42)


# Memeriksa konfigurasi aktif dan mencegah LoRA masuk daftar metode.
def test_frozen_configuration(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_efficiency_study as driver

    settings = driver.read_settings()
    assert driver.planned_trials(settings, 2) == 132
    with pytest.raises(ValueError, match="excluded"):
        driver.train_trial(tmp_path, "unit", {}, "lora", 42, 0.001, "cpu", None)
    settings["methods"].append("lora")
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="heads"):
        driver.read_settings(path)


# Menjalankan seluruh alur kecil termasuk semua fraksi, seal test, profiling, dan pengulangan tanpa retraining.
def test_small_complete_study(monkeypatch, tmp_path, choice_tokenizer):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_efficiency_study as driver

    config = small_qwen_config()
    initial = copy.deepcopy(Qwen3Model(config).state_dict())

    # Mengganti unduhan dengan bobot kecil tetap agar pengujian tidak memakai GPU atau internet.
    def fake_load(**kwargs):
        model = Qwen3Model(config)
        model.load_state_dict(initial)
        return QwenBackbone(model, config_from_qwen(config, 256)), choice_tokenizer

    monkeypatch.setattr(empirical, "load_qwen3", fake_load)
    monkeypatch.setattr(driver, "load_qwen3", fake_load)
    folder = tmp_path / "data"
    folder.mkdir()
    for split in ["train", "selection", "calibration", "test"]:
        count = 12 if split == "train" else 4
        rows = [
            dict(
                id=f"{split}{i}",
                group_id=f"{split}{i}",
                source="unit",
                split=split,
                state=f"{split} hello {i}",
                question="good?",
                options=["yes", "no"],
                target=i % 2,
            )
            for i in range(count)
        ]
        (folder / f"{split}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
    settings = driver.read_settings()
    settings.update(
        fractions=[0.5, 1.0],
        seeds=[42, 43],
        methods=["linear", "adapter"],
        learning_rates=[0.001],
        epochs=2,
        patience=2,
        batch_size=4,
        cache_batch_size=2,
        max_length=256,
        profile_warmup=1,
        profile_repeats=2,
        bootstrap_replicates=100,
        checkpoint_every=1,
    )
    run = tmp_path / "run"
    status = driver.run_study(run, dict(unit=str(folder)), settings, "cpu")
    assert status["status"] == "frozen_study_completed"
    assert not (run / "active.lock").exists()
    import summarize_efficiency_study

    table = summarize_efficiency_study.summarize(run)
    assert len(table) == 5
    assert all(
        row["accuracy_mean_without_tuning_seed"] is not None
        for row in table
        if row["method"] != "readout"
    )
    assert (
        json.loads((run / "costs.json").read_text())["unit"][
            "unique_completed_head_trials"
        ]
        == 8
    )
    assert (run / "unit_learning_curve.svg").is_file()
    assert (run / "comparison.csv").is_file()
    outcomes = list(run.glob("unit/fraction_*/*/lr_*/outcome.json"))
    assert len(outcomes) == 8
    before = {str(path): path.stat().st_mtime_ns for path in outcomes}
    results = json.loads((run / "final_results.json").read_text())
    assert len(results["unit"]["linear"]) == 4
    assert len(results["unit"]["adapter"]) == 4
    assert len(results["unit"]["readout"]) == 1
    assert sum("deployment_profile" in row for row in results["unit"]["linear"]) == 1
    assert (run / "selected_models.json").is_file()
    assert (run / "unit/adapter_minus_linear.json").is_file()
    driver.run_study(run, dict(unit=str(folder)), settings, "cpu")
    assert before == {str(path): path.stat().st_mtime_ns for path in outcomes}
    assert all(
        json.loads(path.read_text())["backbone_trainable_parameters"] == 0
        for path in outcomes
    )
    fit_parts = driver.read_parts(folder, ["train", "selection"])
    cache = empirical.read_cache(run / "unit/fit_cache", fit_parts)
    partial_root = tmp_path / "partial_run"
    partial = driver.train_trial(
        partial_root,
        "unit",
        fit_parts,
        "linear",
        42,
        0.001,
        "cpu",
        cache,
        settings=settings,
        stop_after_steps=1,
    )
    assert partial["status"] == "partial"
    resumed = driver.train_trial(
        partial_root,
        "unit",
        fit_parts,
        "linear",
        42,
        0.001,
        "cpu",
        cache,
        settings=settings,
    )
    assert resumed["status"] == "completed"
    assert (
        resumed["total_deployment_parameters"]
        == cache[0]["parameters"] + resumed["trainable_parameters"]
    )
    partial_weights = torch.load(
        Path(resumed["directory"]) / "last.pt", weights_only=True
    )["model"]
    full = next(
        json.loads(path.read_text())
        for path in outcomes
        if json.loads(path.read_text())["fraction"] == 1.0
        and json.loads(path.read_text())["seed"] == 42
        and json.loads(path.read_text())["variant"] == "linear"
    )
    full_weights = torch.load(Path(full["directory"]) / "last.pt", weights_only=True)[
        "model"
    ]
    for key in full_weights:
        torch.testing.assert_close(
            full_weights[key], partial_weights[key], rtol=0, atol=0
        )
    altered = copy.deepcopy(settings)
    altered["epochs"] = 3
    with pytest.raises(ValueError, match="protocol"):
        driver.run_study(run, dict(unit=str(folder)), altered, "cpu")
