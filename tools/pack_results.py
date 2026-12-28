"""Makes the small result files of the folder `results` from the full files of finished runs.

    python tools/pack_results.py --runs runs

A full file holds the score of every option. A small file holds only the chosen option of every question, which is
enough to calculate every accuracy again. It also keeps the training loss, averaged over ten equal parts of the training.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np

from option_readout.results import average_of_last_losses, choose_best_options, read_scores
from option_readout.settings import RESULTS_FOLDER, RUNS_FOLDER, read_json, write_json

# These files are small already, or hold no answers to questions.
COPY_AS_THEY_ARE = ("latency.json", "cut_s2.json", "cut_s3.json", "whole_s2.json", "whole_s3.json")
STUDIES = ("two_way", "size_and_cut", "half_depth", "content_readout", "content_qwen3", "letter_controls", "collapse_check",
           "joint_readout", "onset_cuts", "confirm_content", "exaone_check", "extra_study", "which_layers", "why_letters")
NOT_IN_THE_PAPER = ("two_way/causal_s0.json", "two_way/two_way_s0.json", "two_way/split_s0.json", "size_and_cut/0.8B_16_s0.json",
                    "size_and_cut/0.8B_20_s0.json", "size_and_cut/2B_20_s0.json")


def pack(content, results_folder):
    questions = {name: content[name] for name in ("id", "task", "answer")}
    is_test = "-test-" in questions["id"][-1]
    question_list = "test_questions.json" if is_test else "validation_questions.json"
    if not (results_folder / question_list).exists():
        write_json(results_folder / question_list, questions)
    assert read_json(results_folder / question_list) == questions, "the runs answer different questions"

    readout_names = ("logits",) if "logits" in content else ("letter", "content", "sum")
    training = dict(content["training"])
    losses = training.pop("losses")
    if losses:
        training["last_loss"] = average_of_last_losses(losses)
        training["loss_in_ten_parts"] = [round(float(np.mean(part)), 3) for part in np.array_split(losses, 10)]
    return {"question_list": question_list,
            "chosen": {name: choose_best_options(read_scores(content, name)) for name in readout_names},
            "training": training}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=RUNS_FOLDER)
    parser.add_argument("--results", type=Path, default=RESULTS_FOLDER)
    options = parser.parse_args()
    for study in STUDIES:
        for file in sorted((options.runs / study).glob("*.json")):
            name = f"{study}/{file.name}"
            if name in NOT_IN_THE_PAPER:
                continue
            target = options.results / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if file.name in COPY_AS_THEY_ARE:
                shutil.copy(file, target)
            else:
                write_json(target, pack(read_json(file), options.results))
            print(name)


if __name__ == "__main__":
    main()
