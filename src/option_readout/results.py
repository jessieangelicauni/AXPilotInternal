"""Reads finished runs, and calculates accuracies and differences.

A result file exists in two forms:
    runs/...     written by an experiment, with the exact score of every option
    results/...  published with the paper, with only the chosen option of every question ("chosen")
The accuracy is the same for both forms.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from option_readout.questions import TASKS
from option_readout.settings import read_json

NUMBER_OF_DRAWS = 10_000


@dataclass
class Run:
    accuracy: np.ndarray  # For every question: 0, 50 or 100 percent right over the two option orders.
    tasks: np.ndarray  # The task of every question.
    question_ids: list
    last_loss: float  # Average training loss of the last 100 steps.
    seconds: float  # Training time.


@lru_cache
def read_question_list(file):
    return read_json(file)


@lru_cache(maxsize=None)
def read_run(file, readout_name="logits"):
    """Reads one result file.

    A model with one readout has its answers under the name "logits". A model that was trained with both readouts
    has them under "letter" and "content", and "sum" adds the two.
    """
    content = read_json(file)
    if "question_list" in content:
        questions = read_question_list(file.parents[1] / content["question_list"])
        chosen_options = content["chosen"][readout_name]
    else:
        questions = content
        chosen_options = choose_best_options(read_scores(content, readout_name))
    correct_options = np.array(questions["answer"])
    accuracy = 100 * (np.array(chosen_options) == correct_options[:, None]).mean(axis=1)
    training = content["training"]
    last_loss = training["last_loss"] if "last_loss" in training else average_of_last_losses(training.get("losses"))
    return Run(accuracy, np.array(questions["task"]), questions["id"], last_loss, training["seconds"])


def read_scores(content, readout_name):
    if readout_name != "sum":
        return content[readout_name]
    return [[log_probabilities(letter) + log_probabilities(option_content)
             for letter, option_content in zip(both_letter_orders, both_content_orders)]
            for both_letter_orders, both_content_orders in zip(content["letter"], content["content"])]


def log_probabilities(scores):
    return np.array(scores) - np.logaddexp.reduce(scores)


def choose_best_options(scores):
    """The option with the highest score, for both option orders of every question."""
    return [[int(np.argmax(option_scores)) for option_scores in both_orders] for both_orders in scores]


def average_of_last_losses(losses):
    return float(np.mean(losses[-100:])) if losses else None


def read_runs(files, readout_name="logits"):
    """Reads several runs that must all answer the same questions. Opens nothing while a run is missing."""
    missing = [str(file) for file in files if not file.exists()]
    if missing:
        raise SystemExit("These runs are not finished, so no result is opened:\n" + "\n".join(missing))
    runs = [read_run(file, readout_name) for file in files]
    for run in runs:
        assert run.question_ids == runs[0].question_ids, "the runs answer different questions"
    return runs


def accuracy_by_task(values, tasks):
    return {task: float(values[tasks == task].mean()) for task in TASKS}


def mean_accuracy(values, tasks):
    """The average of the five tasks, so that a large task does not count more than a small one."""
    return float(np.mean(list(accuracy_by_task(values, tasks).values())))


def average_runs(runs):
    return np.mean([run.accuracy for run in runs], axis=0)


@dataclass
class Difference:
    mean: float
    low: float  # The 95% confidence interval goes from `low` to `high`.
    high: float
    per_seed: list

    def is_clear_gain(self, at_least):
        """The mean is large enough, the interval lies above zero, and every seed gains."""
        return self.mean >= at_least and self.low > 0 and min(self.per_seed) > 0

    def __str__(self):
        seeds = ", ".join(f"{value:+.1f}" for value in self.per_seed)
        return f"{self.mean:+.1f} ({self.low:+.1f} to {self.high:+.1f}), per seed {seeds}"


def confidence_interval(values, tasks):
    """Bootstrap: draw the questions of each task again at random 10,000 times and see how much the mean moves."""
    chance = np.random.default_rng(0)
    means_per_task = []
    for task in TASKS:
        places = np.flatnonzero(tasks == task)
        draws = places[chance.integers(0, len(places), (NUMBER_OF_DRAWS, len(places)))]
        means_per_task.append(values[draws].mean(axis=1))
    low, high = np.percentile(np.mean(means_per_task, axis=0), [2.5, 97.5])
    return float(low), float(high)


def summarize_differences(differences_per_seed, tasks):
    average = np.mean(differences_per_seed, axis=0)
    low, high = confidence_interval(average, tasks)
    return Difference(mean_accuracy(average, tasks), low, high,
                      [mean_accuracy(values, tasks) for values in differences_per_seed])


def compare(runs, other_runs):
    """How many points `runs` is ahead of `other_runs`. Runs with the same place in the lists have the same seed."""
    if len(other_runs) == 1:
        other_runs = other_runs * len(runs)
    differences = [run.accuracy - other.accuracy for run, other in zip(runs, other_runs, strict=True)]
    return summarize_differences(differences, runs[0].tasks)


def print_accuracy(name, runs, note=""):
    tasks = runs[0].tasks
    average = average_runs(runs)
    seeds = " ".join(f"{mean_accuracy(run.accuracy, tasks):.1f}" for run in runs)
    by_task = "  ".join(f"{task} {value:.1f}" for task, value in accuracy_by_task(average, tasks).items())
    print(f"{name:32s} {mean_accuracy(average, tasks):5.1f}%  | per seed {seeds} | {by_task}{note}")
