import importlib.util
import json
from pathlib import Path
import sys
import pytest


# Memastikan skrip perbandingan memasangkan seed dan menolak hasil dengan protokol
# training yang berbeda.
def test_comparison_cli_pairs_seeds_and_rejects_training_confounds(
    tmp_path, monkeypatch
):
    settings = importlib.util.spec_from_file_location(
        "compare_script",
        Path(__file__).resolve().parents[1] / "scripts/compare_runs.py",
    )
    module = importlib.util.module_from_spec(settings)
    settings.loader.exec_module(module)
    paths = {"a": [], "b": []}
    for arm in paths:
        for seed in (42, 43):
            predictions = [
                dict(
                    id=str(index),
                    group_id=str(index // 2),
                    pair_id=str(index // 2),
                    target=index % 2,
                    prediction=index % 2 if arm == "b" else 1 - index % 2,
                )
                for index in range(8)
            ]
            report = dict(
                training_seed=seed,
                split="test",
                predictions=predictions,
                data={"test": {"digest": "same-items"}},
                training_data={"train": {"digest": "same-training"}},
                training_config={
                    "seed": seed,
                    "device": "cpu",
                    "epochs": 2,
                    "amp": "none",
                },
                experiment={"spec": {"model": {"max_length": 32, "backbone": "qwen3"}}},
            )
            path = tmp_path / f"{arm}{seed}.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            paths[arm].append(str(path))
    output = tmp_path / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_runs",
            "--a",
            *paths["a"],
            "--b",
            *paths["b"],
            "--replicates",
            "100",
            "--output",
            str(output),
        ],
    )
    module.main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["accuracy_difference_b_minus_a"] == 1.0
    changed = json.loads(Path(paths["b"][0]).read_text(encoding="utf-8"))
    changed["training_config"]["epochs"] = 9
    Path(paths["b"][0]).write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="confounded"):
        module.main()

    changed["training_config"]["epochs"] = 2
    changed["experiment"]["design"] = {"version": 999}
    Path(paths["b"][0]).write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="confounded"):
        module.main()
