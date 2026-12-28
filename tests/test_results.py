"""Checks the calculations, and checks that the published results give the numbers of the paper."""
import numpy as np
import pytest

from option_readout.results import Run, average_runs, compare, mean_accuracy, read_runs
from option_readout.questions import TASKS
from option_readout.settings import RESULTS_FOLDER, TRAINING_SETTINGS, read_config

# Table 6 of the paper: accuracy by letter and by option content on the closed test questions.
FINAL_TEST = {
    "confirm_content/qwen3_1.7B_14": (40.5, 63.8),
    "confirm_content/qwen3.5_4B_12": (44.9, 76.0),
    "confirm_content/qwen3.5_2B_12": (70.6, 73.3),
    "extra_study/hyperclova_0.5B_12": (40.5, 64.6),
    "extra_study/kanana_2.1B_16": (40.6, 75.5),
    "extra_study/exaone_1.2B_15_start": (48.4, 63.4),
    "confirm_content/qwen3_1.7B_28": (72.2, 70.4),
    "confirm_content/qwen3_0.6B_28": (61.3, 59.2),
    "confirm_content/qwen3.5_0.8B_24": (69.0, 67.9),
}


def make_run(accuracy):
    return Run(np.array(accuracy, dtype=float), np.array(TASKS), list(TASKS), last_loss=0, seconds=0)


def test_every_task_counts_the_same():
    tasks = np.array(["kmmlu", "kmmlu", "kmmlu", "boolq", "copa", "hellaswag", "wic"])
    assert mean_accuracy(np.array([100, 100, 100, 0, 0, 0, 0]), tasks) == 20


def test_compare_gives_mean_interval_and_seeds():
    gain = compare([make_run([100] * 5), make_run([50] * 5)], [make_run([0] * 5), make_run([0] * 5)])
    assert (gain.mean, gain.low, gain.high) == (75, 75, 75)
    assert gain.per_seed == [100, 50]
    assert gain.is_clear_gain(at_least=3)


def test_missing_runs_stop_the_report(tmp_path):
    with pytest.raises(SystemExit):
        read_runs([tmp_path / "not_there.json"])


@pytest.mark.parametrize("name", FINAL_TEST)
def test_results_give_the_numbers_of_the_final_test(name):
    for readout, expected in zip(("letter", "content"), FINAL_TEST[name]):
        runs = read_runs([RESULTS_FOLDER / f"{name}_{readout}_s{seed}.json" for seed in (1, 2, 3)])
        assert round(mean_accuracy(average_runs(runs), runs[0].tasks), 1) == expected


def test_shared_settings_match_the_rules_written_before_the_runs():
    first_rule, final_rule = read_config("two_way"), read_config("confirm_content")
    test = dict(final_rule["test"])
    assert TRAINING_SETTINGS["first_kmmlu_test_question"] == test.pop("kmmlu_skip")
    assert TRAINING_SETTINGS["test_questions"] == test
    assert TRAINING_SETTINGS["training_questions"] == first_rule["train"]
    assert TRAINING_SETTINGS["validation_questions"] == first_rule["screen"]
    assert TRAINING_SETTINGS["first_kmmlu_validation_question"] == first_rule["kmmlu_screen_start"]
    assert (TRAINING_SETTINGS["learning_rate"], TRAINING_SETTINGS["batch_size"], TRAINING_SETTINGS["epochs"]) == (
        first_rule["lr"], first_rule["batch"], first_rule["epochs"])
