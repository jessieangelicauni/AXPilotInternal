"""Experiment 3: can we predict which pruned models fail with letters? The answer was no (Table 10 of the paper).

    python experiments/3_predict_failures.py read-layers --only qwen3_0.6B
    python experiments/3_predict_failures.py run
    python experiments/3_predict_failures.py report

`read-layers` looks for the first layer of an untrained model where the right option can be read from the option ends.
The idea was that a model learns letters only if it keeps this layer. `run` trains eight new pruned models to test it.
Rule written before the runs: configs/onset_cuts.json.
"""
from option_readout.experiment import Plan, read_options, run_plans
from option_readout.layer_probe import (CHANCE, PARTS, TASKS_TO_READ, choose_short_questions, read_option_ends,
                                        score_layer)
from option_readout.models import load_model
from option_readout.prompts import build_prompt
from option_readout.results import mean_accuracy, print_accuracy, read_runs
from option_readout.settings import MODELS, read_config

RULE = read_config("onset_cuts")
LEARNED_FROM = 55  # A model has learned the tasks when its mean accuracy is at least this high.
CUTS_AGAINST_THE_HALF_RULE = (("0.8B", 10), ("2B", 10), ("4B", 14))


def make_plans():
    return [Plan(file_of(cut), f"{cut['family']}_{cut['size']}", cut["layers"], "letter") for cut in RULE["cuts"]]


def file_of(cut):
    return f"onset_cuts/{cut['size']}_{cut['layers']}_s0.json"


def report(folder):
    number_right, right_against_half_rule = 0, 0
    for cut in RULE["cuts"]:
        runs = read_runs([folder / file_of(cut)])
        learned = mean_accuracy(runs[0].accuracy, runs[0].tasks) >= LEARNED_FROM
        prediction_is_right = learned == cut["learns"]
        number_right += prediction_is_right
        if (cut["size"], cut["layers"]) in CUTS_AGAINST_THE_HALF_RULE:
            right_against_half_rule += prediction_is_right
        prediction = f" | predicted: {'learns' if cut['learns'] else 'fails'}, {'right' if prediction_is_right else 'WRONG'}"
        print_accuracy(f"{cut['family']}_{cut['size']}, {cut['layers']} layers", runs, prediction)
    print(f"{number_right} of {len(RULE['cuts'])} predictions are right. The rule asked for 7.")
    print(f"{right_against_half_rule} of 3 are right where 'keep half of the layers' says the opposite. The rule asked for 2.")


def read_layers(options):
    for model_key in MODELS:
        if options.only not in model_key:
            continue
        model, tokenizer, _ = load_model(model_key, None, options.device)
        model.float()
        states, answers = {}, {}
        for task in TASKS_TO_READ:
            for part in PARTS:
                questions = choose_short_questions(task, part, options.a_few_questions)
                prompts = [build_prompt(tokenizer, question) for question in questions]
                states[task, part] = read_option_ends(model, prompts)
                answers[task, part] = [question["correct_option"] for question in questions]
        accuracy = {}
        for layer in range(2, len(model.model.layers) + 1, 2):
            accuracy[layer] = sum(score_layer(states, answers, task, layer) for task in TASKS_TO_READ) / len(TASKS_TO_READ)
            print(f"{model_key}, after layer {layer}: {accuracy[layer]:.1f}%", flush=True)
        needed = CHANCE + 0.9 * (max(accuracy.values()) - CHANCE)
        first_layer = min(layer for layer, value in accuracy.items() if value >= needed)
        print(f"{model_key}: the right option can be read from layer {first_layer} on")


if __name__ == "__main__":
    options = read_options(__doc__, commands=("read-layers", "run", "report"))
    if options.command == "read-layers":
        read_layers(options)
    elif options.command == "run":
        run_plans(make_plans(), options)
    else:
        report(options.results)
