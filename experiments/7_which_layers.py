"""Experiment 7: does it matter which layers are removed? (Table 7 of the paper)

    python experiments/7_which_layers.py measure-influence
    python experiments/7_which_layers.py run
    python experiments/7_which_layers.py report

Qwen3-1.7B keeps 14 of its 28 layers, chosen in three ways: the first 14 (from experiment 4), the first 13 and the
final one ("last"), and the 14 layers that change the states most ("useful").
Rule written before the runs: configs/which_layers.json.
"""
import numpy as np
import torch

from option_readout.experiment import Plan, load_questions, read_options, run_plans
from option_readout.models import load_model
from option_readout.prompts import build_prompt
from option_readout.results import average_runs, compare, mean_accuracy, print_accuracy, read_runs
from option_readout.settings import read_config

STUDY = read_config("which_layers")
MODEL = "qwen3_1.7B"
LETTERS_FAIL_BELOW = 50


def files_of(choice, readout):
    if choice == "first 14":
        return [f"confirm_content/{MODEL}_14_{readout}_s{seed}.json" for seed in STUDY["seeds"]]
    return [f"which_layers/{choice}_{readout}_s{seed}.json" for seed in STUDY["seeds"]]


def make_plans():
    plans = []
    for place, seed in enumerate(STUDY["seeds"]):
        for choice, layers in STUDY["kept"].items():
            for readout in STUDY["readouts"]:
                plans.append(Plan(files_of(choice, readout)[place], MODEL, layers, readout, seed,
                                  use_test_questions=True, use_shared_tokenizer=True))
    return plans


@torch.no_grad()
def measure_influence(options):
    """Influence of a layer: how much it turns the states that pass through it (1 minus the mean cosine)."""
    model, tokenizer, _ = load_model(MODEL, None, options.device)
    questions, _, _ = load_questions(Plan("", MODEL, None, "letter", use_test_questions=True), tokenizer)
    places = np.linspace(0, len(questions) - 1, STUDY["influence"]["questions"]).astype(int)
    total_similarity = torch.zeros(len(model.model.layers), dtype=torch.float64)
    number_of_tokens = 0

    def watch(layer_number):
        def add_similarity(layer, inputs, named_inputs, output):
            before = inputs[0] if inputs else named_inputs["hidden_states"]
            after = output[0] if isinstance(output, tuple) else output
            total_similarity[layer_number] += torch.cosine_similarity(before.float(), after.float(), dim=-1).sum().item()
        return add_similarity

    for layer_number, layer in enumerate(model.model.layers):
        layer.register_forward_hook(watch(layer_number), with_kwargs=True)
    for place in places:
        tokens = build_prompt(tokenizer, questions[place]).tokens
        model.model(input_ids=torch.tensor([tokens], device=options.device), use_cache=False)
        number_of_tokens += len(tokens)
    influence = (1 - total_similarity / number_of_tokens).tolist()
    most_influence_first = sorted(range(len(influence)), key=lambda layer: -influence[layer])
    print("influence of each layer:", [round(value, 4) for value in influence])
    print("the 14 layers with the most influence:", sorted(most_influence_first[:14]))


def report(folder):
    choices = ("first 14", *STUDY["kept"])
    runs = {(choice, readout): read_runs([folder / file for file in files_of(choice, readout)])
            for choice in choices for readout in STUDY["readouts"]}
    for choice in choices:
        letter, content = runs[choice, "letter"], runs[choice, "content"]
        print_accuracy(f"{choice} letter", letter)
        print_accuracy(f"{choice} content", content)
        gain = compare(content, letter)
        letters_fail = mean_accuracy(average_runs(letter), letter[0].tasks) < LETTERS_FAIL_BELOW
        print(f"    content minus letter: {gain}. Repair {'holds' if gain.is_clear_gain(at_least=3) else 'fails'}, "
              f"letters {'fail' if letters_fail else 'do not fail'}.")
    print("\nRead by content, against the first 14 layers:")
    for choice in STUDY["kept"]:
        print(f"  {choice}: {compare(runs[choice, 'content'], runs['first 14', 'content'])}")


if __name__ == "__main__":
    options = read_options(__doc__, commands=("measure-influence", "run", "report"))
    if options.command == "measure-influence":
        measure_influence(options)
    elif options.command == "run":
        run_plans(make_plans(), options)
    else:
        report(options.results)
