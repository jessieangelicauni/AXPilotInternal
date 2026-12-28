"""Experiment 5: pruned models made in Korea, read with their start token (Table 6 of the paper).

    python experiments/5_korean_models.py run
    python experiments/5_korean_models.py report

HyperCLOVA X, EXAONE and Kanana expect a special start token before every text. EXAONE was first tested without it
in experiment 4. Here a small check shows how much this matters, and all three models are tested with the token.
Rules written before the runs: configs/exaone_check.json and configs/extra_study.json.
"""
from option_readout.experiment import Plan, read_options, run_plans
from option_readout.results import compare, mean_accuracy, print_accuracy, read_runs
from option_readout.settings import read_config

CHECK = read_config("exaone_check")
STUDY = read_config("extra_study")
KOREAN_MODELS = {
    "hyperclova_0.5B_12": ("hyperclova_0.5B", 12),
    "exaone_1.2B_15_start": ("exaone_1.2B", 15),
    "kanana_2.1B_16": ("kanana_2.1B", 16),
}


def files_of(name, readout):
    return [f"extra_study/{name}_{readout}_s{seed}.json" for seed in STUDY["seeds"]]


def make_plans():
    plans = []
    for name, arm in CHECK["arms"].items():
        plans.append(Plan(f"exaone_check/{name}.json", "exaone_1.2B", arm["layers"], arm["readout"], CHECK["seed"],
                          use_shared_tokenizer=True, use_start_token=arm["start_token"]))
    for name, (model, layers) in KOREAN_MODELS.items():
        for place, seed in enumerate(STUDY["seeds"]):
            for readout in ("letter", "content"):
                plans.append(Plan(files_of(name, readout)[place], model, layers, readout, seed, use_test_questions=True,
                                  use_shared_tokenizer=True, use_start_token=True))
    return plans


def report_exaone_check(folder):
    print("Why does EXAONE learn little without its start token? One seed, validation questions:")
    runs = {name: read_runs([folder / f"exaone_check/{name}.json"]) for name in CHECK["arms"]}
    for name, one_run in runs.items():
        print_accuracy(name, one_run)
    print(f"  effect of the start token: {compare(runs['cut_content_start'], runs['cut_content'])}")
    best_pruned = max(("cut_letter", "cut_content"), key=lambda name: mean_accuracy(runs[name][0].accuracy, runs[name][0].tasks))
    print(f"  effect of the removed layers: {compare(runs['whole_letter'], runs[best_pruned])}")


def report_korean_models(folder):
    print("\nModels made in Korea, with start token. Closed test questions, three seeds. Needed: 3 points, every seed.")
    for name in KOREAN_MODELS:
        letter, content = (read_runs([folder / file for file in files_of(name, readout)]) for readout in ("letter", "content"))
        print_accuracy(f"{name} letter", letter)
        print_accuracy(f"{name} content", content)
        gain = compare(content, letter)
        print(f"    content minus letter: {gain}. {'Holds' if gain.is_clear_gain(at_least=3) else 'Fails'}")


if __name__ == "__main__":
    options = read_options(__doc__)
    if options.command == "run":
        run_plans(make_plans(), options)
    else:
        report_exaone_check(options.results)
        report_korean_models(options.results)
