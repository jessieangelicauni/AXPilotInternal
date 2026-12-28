"""Experiment 8: where does the answer get lost inside a pruned model that must reply with a letter?

    python experiments/8_why_letters_fail.py run
    python experiments/8_why_letters_fail.py report

It looks inside the letter models of Qwen3-1.7B from experiment 4: pruned (14 layers) and full (28 layers).
Nothing is trained in the language model. Two things are done:
1. Probes. A small classifier tries to read the answer from the states of a layer: at the end of the options
   ("option"), and at the last token of the prompt, where the letter must be named ("last").
2. Blocks. In some layers of the full model, the tokens after the last option may not look back at the options.
Rule written before the runs: configs/why_letters.json.
"""
from pathlib import Path

import numpy as np
import torch

from option_readout.experiment import Plan, empty_graphics_memory, load_questions, read_options
from option_readout.frozen_head import fit_pattern, hide_missing_options
from option_readout.models import add_lora, hidden_size, load_model, trained_weights
from option_readout.prompts import build_prompt
from option_readout.questions import every_option_order, reorder_options, take_a_few
from option_readout.readouts import MOST_OPTIONS, fill_to_same_length
from option_readout.results import mean_accuracy, summarize_differences
from option_readout.settings import read_config, read_json, write_json

STUDY = read_config("why_letters")
MODEL = "qwen3_1.7B"
QUESTIONS_AT_ONCE = 16
PLACES = ("option", "last")
LOWER_LAYERS, UPPER_LAYERS = range(0, 14), range(14, 28)


def file_of(name, seed):
    return f"why_letters/{name}_s{seed}.json"


# ---------- Prepare the questions ----------

class AskedQuestions:
    """All questions in both option orders, as prompts, with the correct place and the number of options."""

    def __init__(self, tokenizer, questions):
        asked = [reorder_options(question, order) for question in questions for order in every_option_order(question)]
        self.prompts = [build_prompt(tokenizer, question) for question in asked]
        self.correct_places = torch.tensor([question["correct_option"] for question in asked])
        self.number_of_options = torch.tensor([len(question["options"]) for question in asked])


# ---------- Hide the options in some layers ----------

class HideOptions:
    """In the given layers, the tokens after the last option cannot look at the options.

    As a control, the same number of tokens just before the options can be hidden instead.
    """

    def __init__(self, model, layers, hide_text_before_instead=False):
        self.hide_text_before_instead = hide_text_before_instead
        self.mask = None
        self.hooks = [model.model.layers[layer].self_attn.register_forward_pre_hook(self.use_mask, with_kwargs=True)
                      for layer in layers]

    def use_mask(self, layer, inputs, named_inputs):
        return inputs, {**named_inputs, "attention_mask": self.mask}

    def prepare_mask(self, prompts, length, device):
        """mask[question, 0, reader, seen] is True when the token `reader` may look at the token `seen`."""
        left_to_right = torch.ones(length, length, dtype=torch.bool, device=device).tril()
        self.mask = left_to_right[None, None].repeat(len(prompts), 1, 1, 1)
        for row, prompt in enumerate(prompts):
            first_hidden, after_hidden = prompt.first_option_token, prompt.option_ends[-1] + 1
            readers = slice(after_hidden, len(prompt.tokens))
            if self.hide_text_before_instead:
                number_hidden = after_hidden - first_hidden
                first_hidden, after_hidden = max(0, first_hidden - number_hidden), first_hidden
            self.mask[row, 0, readers, first_hidden:after_hidden] = False

    def remove(self):
        for hook in self.hooks:
            hook.remove()


# ---------- Read states ----------

@torch.no_grad()
def read_states(model, prompts, layers_to_read=(), hidden_options=None):
    """Returns the final state of the last token, and for each wanted layer the states at the two places."""
    size, layers = hidden_size(model), model.model.layers
    final_states = torch.zeros(len(prompts), size)
    states = {layer: {"option": torch.zeros(len(prompts), MOST_OPTIONS, size, dtype=torch.float16),
                      "last": torch.zeros(len(prompts), size, dtype=torch.float16)} for layer in layers_to_read}
    layer_outputs, hooks = {}, []

    def remember_output(layer_number):
        def remember(layer, inputs, output):
            layer_outputs[layer_number] = output[0] if isinstance(output, tuple) else output
        return remember

    for layer_number in layers_to_read:
        hooks.append(layers[layer_number - 1].register_forward_hook(remember_output(layer_number)))
    from_short_to_long = sorted(range(len(prompts)), key=lambda number: len(prompts[number].tokens))
    for start in range(0, len(prompts), QUESTIONS_AT_ONCE):
        numbers = from_short_to_long[start:start + QUESTIONS_AT_ONCE]
        batch = [prompts[number] for number in numbers]
        tokens, mask, lengths = fill_to_same_length([prompt.tokens for prompt in batch], model.device)
        if hidden_options:
            hidden_options.prepare_mask(batch, tokens.shape[1], model.device)
        output = model.model(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
        for row, number in enumerate(numbers):
            final_states[number] = output[row, lengths[row] - 1].float().cpu()
        for layer_number in layers_to_read:
            normalized = model.model.norm(layer_outputs[layer_number])
            for row, (number, prompt) in enumerate(zip(numbers, batch)):
                option_ends = prompt.option_ends
                states[layer_number]["option"][number, :len(option_ends)] = normalized[row, option_ends].half().cpu()
                states[layer_number]["last"][number] = normalized[row, lengths[row] - 1].half().cpu()
    for hook in hooks:
        hook.remove()
    return final_states, states


# ---------- Probes ----------

def probe(states_to_fit, questions_to_fit, states_to_score, questions_to_score, place, device):
    """Fits a small classifier and says for every scored question whether it finds the right option.

    The penalty is chosen on the last fifth of the questions to fit.
    """
    number_to_fit = int(0.8 * len(states_to_fit) / 2) * 2  # Both orders of a question stay on the same side.
    fitted, held_back = slice(0, number_to_fit), slice(number_to_fit, None)
    correct_places = questions_to_fit.correct_places.to(device)
    number_of_options = questions_to_fit.number_of_options.to(device)
    states = states_to_fit.float().to(device)
    usual_size = states[fitted].flatten(0, -2).square().mean(0).sqrt() + 1e-6
    states = states / usual_size

    best_accuracy, best_penalty, best_pattern = -1, None, None
    for penalty in STUDY["probes"]["penalties"]:
        pattern = fit_pattern(states[fitted], correct_places[fitted], number_of_options[fitted], penalty,
                              most_steps=200, history_size=10, letters=place == "last")
        chosen = hide_missing_options(states[held_back] @ pattern, number_of_options[held_back]).argmax(-1)
        accuracy = (chosen == correct_places[held_back]).float().mean().item()
        if accuracy > best_accuracy:
            best_accuracy, best_penalty, best_pattern = accuracy, penalty, pattern
    scores = states_to_score.float().to(device) / usual_size @ best_pattern
    chosen = hide_missing_options(scores, questions_to_score.number_of_options).argmax(-1)
    return {"penalty": best_penalty, "right": (chosen.cpu() == questions_to_score.correct_places).int().tolist()}


# ---------- Run ----------

def load_trained_letter_model(details, seed, options):
    """The model of experiment 4 with its trained weights."""
    model, tokenizer, letter_patterns = load_model(MODEL, details["layers"], options.device)
    add_lora(model)
    weights_file = options.runs / f"confirm_content/{details['weights']}_s{seed}.pt"
    saved, current = torch.load(weights_file, weights_only=True)["lora"], trained_weights(model)
    assert set(saved) == set(current), "the saved weights belong to another model"
    with torch.no_grad():
        for name, weight in saved.items():
            current[name].copy_(weight)
    return model.eval(), tokenizer, letter_patterns.float().cpu()


def look_inside(name, details, seed, options):
    model, tokenizer, letter_patterns = load_trained_letter_model(details, seed, options)
    training, validation, _ = load_questions(Plan("", MODEL, None, "letter", use_shared_tokenizer=True), tokenizer)
    # Every second training question, in a random order that is always the same.
    training = [training[place] for place in np.random.default_rng(0).permutation(len(training))[::2]]
    if options.a_few_questions:
        training, validation = (take_a_few(part, options.a_few_questions) for part in (training, validation))
    to_fit, to_score = AskedQuestions(tokenizer, training), AskedQuestions(tokenizer, validation)

    def letters_are_right(final_states):
        scores = hide_missing_options(final_states @ letter_patterns.T, to_score.number_of_options)
        return (scores.argmax(-1) == to_score.correct_places).int().tolist()

    final_states, states_to_score = read_states(model, to_score.prompts, details["read"])
    result = {"task": [question["task"] for question in validation], "probes": {}, "letter": letters_are_right(final_states)}
    for layer in details["read"]:  # One layer at a time, to save memory.
        _, states_to_fit = read_states(model, to_fit.prompts, [layer])
        result["probes"][layer] = {place: probe(states_to_fit[layer][place], to_fit, states_to_score[layer][place], to_score,
                                                place, options.device) for place in PLACES}
        print(f"{name}, seed {seed}: layer {layer} is done", flush=True)
    if name == "whole":
        for block, layers in (("none", []), ("lower", LOWER_LAYERS), ("upper", UPPER_LAYERS), ("control", UPPER_LAYERS)):
            hidden_options = HideOptions(model, layers, hide_text_before_instead=block == "control")
            final_states, _ = read_states(model, to_score.prompts, hidden_options=hidden_options)
            result[f"block_{block}"] = letters_are_right(final_states)
            hidden_options.remove()
        same = np.mean(np.array(result["block_none"]) == np.array(result["letter"]))
        assert same > 0.99, "hiding nothing must not change the answers"
    return result


def run(options):
    for name, details in STUDY["models"].items():
        for seed in STUDY["seeds"]:
            file = options.runs / file_of(name, seed)
            if options.only not in str(Path(file).name) or file.exists():
                continue
            torch.manual_seed(seed)
            write_json(file, look_inside(name, details, seed, options))
            print(f"wrote {file}", flush=True)
            empty_graphics_memory()


# ---------- Report ----------

def report(folder):
    files = {(name, seed): folder / file_of(name, seed) for name in STUDY["models"] for seed in STUDY["seeds"]}
    missing = [str(file) for file in files.values() if not file.exists()]
    if missing:
        raise SystemExit("These runs are not finished, so no result is opened:\n" + "\n".join(missing))
    results = {key: read_json(file) for key, file in files.items()}
    tasks = np.array(results["cut", STUDY["seeds"][0]]["task"])

    def accuracy_per_seed(name, find_answers):
        """For every seed: percent right per question, averaged over the two option orders."""
        return [100 * np.array(find_answers(results[name, seed])).reshape(-1, 2).mean(axis=1) for seed in STUDY["seeds"]]

    def letters(name):
        return accuracy_per_seed(name, lambda result: result["letter"])

    def probes(name, layer, place):
        return accuracy_per_seed(name, lambda result: result["probes"][str(layer)][place]["right"])

    def blocked(block):
        return accuracy_per_seed("whole", lambda result: result[f"block_{block}"])

    def show(label, values):
        print(f"{label:32s} {mean_accuracy(np.mean(values, axis=0), tasks):.1f}%")

    def difference(label, values, other_values):
        result = summarize_differences([one - other for one, other in zip(values, other_values)], tasks)
        print(f"{label}: {result}")
        return result

    for name, details in STUDY["models"].items():
        show(f"{name}, letter", letters(name))
        for layer in details["read"]:
            for place in PLACES:
                show(f"{name}, layer {layer}, probe {place}", probes(name, layer, place))
    for block in ("lower", "upper", "control"):
        show(f"whole, options hidden: {block}", blocked(block))

    print()
    knows = difference("pruned: option probe minus letter", probes("cut", 14, "option"), letters("cut"))
    arrives = difference("pruned: option probe minus last probe", probes("cut", 14, "option"), probes("cut", 14, "last"))
    early = difference("full, layer 14: option probe minus last probe", probes("whole", 14, "option"), probes("whole", 14, "last"))
    late = difference("full, layer 28: last probe minus letter", probes("whole", 28, "last"), letters("whole"))
    cost = {block: difference(f"full: points lost when the options are hidden, {block}", letters("whole"), blocked(block)).per_seed
            for block in ("lower", "upper", "control")}
    last_probe_stays_low = max(mean_accuracy(values, tasks) for values in probes("cut", 14, "last")) < 50
    upper_layers_carry_it = all(upper >= 20 and lower <= upper / 4 and control <= 5
                                for lower, upper, control in zip(cost["lower"], cost["upper"], cost["control"]))
    verdicts = {
        "1. The pruned model knows the right option": knows.low > 0 and min(knows.per_seed) >= 10,
        "2. The answer does not arrive at the last token": last_probe_stays_low and min(arrives.per_seed) >= 10,
        "3. In the full model it arrives later": min(early.per_seed) >= 10 and min(late.per_seed) >= -5,
        "4. The upper layers carry it there": upper_layers_carry_it,
    }
    print()
    for claim, holds in verdicts.items():
        print(f"{claim}: {'holds' if holds else 'fails'}")


if __name__ == "__main__":
    options = read_options(__doc__)
    if options.command == "run":
        run(options)
    else:
        report(options.results)
