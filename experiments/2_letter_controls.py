"""Experiment 2: can a simpler change rescue the letter readout of a pruned model? (Table 5 of the paper)

    python experiments/2_letter_controls.py run
    python experiments/2_letter_controls.py report

Four changes are tried: train the letter patterns too, train longer, use other training settings, and train letters
and option content together. The models answer the 3,310 validation questions.
Rules written before the runs: configs/letter_controls.json, configs/collapse_check.json, configs/joint_readout.json.
"""
from option_readout.experiment import Plan, read_options, run_plans
from option_readout.results import accuracy_by_task, compare, mean_accuracy, print_accuracy, read_run, read_runs
from option_readout.settings import read_config

CONTROLS = read_config("letter_controls")
OTHER_SETTINGS = read_config("collapse_check")
TRAINED_TOGETHER = read_config("joint_readout")


def make_plans():
    plans = []
    for arm in CONTROLS["arms"]:
        plans.append(Plan(f"letter_controls/{arm['name']}_s0.json", f"{arm['family']}_{arm['size']}", arm["layers"], "letter",
                          epochs=arm["epochs"], train_letter_patterns=arm["head"] == "trained"))
    for size, layers in OTHER_SETTINGS["configurations"]:
        for name, setting in OTHER_SETTINGS["settings"].items():
            plans.append(Plan(f"collapse_check/{size}_{layers}_{name}.json", f"qwen3.5_{size}", layers, "letter",
                              seed=setting["seed"], learning_rate=setting["lr"]))
    for model in TRAINED_TOGETHER["models"]:
        plans.append(Plan(file_trained_together(model), f"{model['family']}_{model['size']}", model["layers"], "both"))
    return plans


def file_trained_together(model):
    return f"joint_readout/{model['size']}_{model['layers']}_s0.json"


def report_trained_patterns_and_longer_training(folder):
    print("Letter patterns trained too (head), or six epochs instead of two (long):")
    for name, (content_file, letter_file) in CONTROLS["compare"].items():
        control = read_runs([folder / f"letter_controls/{name}_s0.json"])
        print_accuracy(name, control)
        print(f"    content minus this control: {compare(read_runs([folder / content_file]), control)}")
        print(f"    letter without the change, minus this control: {compare(read_runs([folder / letter_file]), control)}")


def report_other_settings(folder):
    print("\nOther training settings. Mean of the four KoBEST tasks, where guessing gives 43.8%:")
    for size, layers in OTHER_SETTINGS["configurations"]:
        files = {"first run": f"size_and_cut/{size}_{layers}_s0.json"}
        for name in OTHER_SETTINGS["settings"]:
            files[name] = f"collapse_check/{size}_{layers}_{name}.json"
        for name, file in files.items():
            run = read_run(folder / file)
            tasks = accuracy_by_task(run.accuracy, run.tasks)
            four_tasks = (sum(tasks.values()) - tasks["kmmlu"]) / 4
            print(f"  Qwen3.5-{size}, {layers} layers, {name}: {four_tasks:.1f}%")


def report_trained_together(folder):
    print("\nLetters and option content trained together:")
    models_that_gain = 0
    for model in TRAINED_TOGETHER["models"]:
        name = f"{model['family']}_{model['size']}, {model['layers']} layers"
        file = folder / file_trained_together(model)
        alone = [read_runs([folder / model[readout]]) for readout in ("letter", "content") if readout in model]
        best_alone = max(alone, key=lambda runs: mean_accuracy(runs[0].accuracy, runs[0].tasks))
        for readout in ("letter", "content", "sum"):
            print_accuracy(f"{name}, {readout}", read_runs([file], readout))
        gain = compare(read_runs([file], "sum"), best_alone)
        models_that_gain += gain.is_clear_gain(at_least=1.5)
        print(f"    sum minus the best model trained alone: {gain}")
    print(f"  {models_that_gain} of {len(TRAINED_TOGETHER['models'])} models gain. The rule asked for 3.")


if __name__ == "__main__":
    options = read_options(__doc__)
    if options.command == "run":
        run_plans(make_plans(), options)
    else:
        report_trained_patterns_and_longer_training(options.results)
        report_other_settings(options.results)
        report_trained_together(options.results)
