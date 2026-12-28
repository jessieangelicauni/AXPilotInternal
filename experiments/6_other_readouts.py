"""Experiment 6: option content against two other ways to avoid letters (Table 8 of the paper).

    python experiments/6_other_readouts.py run
    python experiments/6_other_readouts.py time
    python experiments/6_other_readouts.py report

Frozen head: the language model is not trained, only one small list of numbers is fitted.
Full-text scoring: each option is written after "Answer:" in its own text, and its words are scored.
The letter and content runs come from experiment 4.
Rule written before the runs: configs/extra_study.json, part "rivals".
"""
import torch

from option_readout.experiment import Plan, empty_graphics_memory, read_options, run_plans
from option_readout.models import load_model
from option_readout.prompts import Prompt
from option_readout.readouts import content_readout, full_text_readout
from option_readout.results import compare, print_accuracy, read_runs
from option_readout.settings import MODELS, read_config, read_json, write_json
from option_readout.timing import make_random_prompt, measure_in_turns, use_fast_programs

STUDY = read_config("extra_study")
SEEDS = STUDY["seeds"]
PRUNED_MODELS = {"qwen3_1.7B_14": ("qwen3_1.7B", 14), "qwen3.5_4B_12": ("qwen3.5_4B", 12)}


def files_of(name, readout):
    if readout in ("letter", "content"):
        return [f"confirm_content/{name}_{readout}_s{seed}.json" for seed in SEEDS]
    if readout == "frozen":  # The frozen head has no random start, so one run is enough.
        return [f"extra_study/{name}_frozen_s{SEEDS[0]}.json"]
    return [f"extra_study/{name}_text_s{seed}.json" for seed in SEEDS]


def make_plans():
    plans = []
    for name, (model, layers) in PRUNED_MODELS.items():
        plans.append(Plan(files_of(name, "frozen")[0], model, layers, "frozen", SEEDS[0], use_test_questions=True,
                          use_shared_tokenizer=True, penalties=tuple(STUDY["frozen_penalties"])))
        for file, seed in zip(files_of(name, "full_text"), SEEDS):
            plans.append(Plan(file, model, layers, "full_text", seed, use_test_questions=True, use_shared_tokenizer=True))
    return plans


def measure_time(options):
    """One question of 60 tokens with four options of 10 tokens."""
    results = {}
    for name, (model_key, layers) in PRUNED_MODELS.items():
        model, _, _ = load_model(model_key, layers, options.device)
        if MODELS[model_key]["reads_both_ways"] and options.device == "cuda":
            use_fast_programs(model)
        one_text = make_random_prompt(100, option_ends=[69, 79, 89, 99])
        question, options_part = one_text.tokens[:60], one_text.tokens[60:]
        four_texts = [question + options_part[start:start + 10] for start in (0, 10, 20, 30)]
        full_text = Prompt(tokens=four_texts[0], texts_per_option=four_texts, shared_length=len(question))
        times = measure_in_turns(model, {"content": (content_readout(model), [one_text]),
                                         "text": (full_text_readout(), [full_text])})
        results[name] = {readout: values["median_ms"] for readout, values in times.items()}
        print(name, results[name], flush=True)
        del model
        empty_graphics_memory()
    write_json(options.runs / "extra_study/latency.json", results, indent=1)


def report(folder):
    times = read_json(folder / "extra_study/latency.json")
    for name in PRUNED_MODELS:
        runs = {}
        for readout in ("letter", "frozen", "full_text", "content"):
            runs[readout] = read_runs([folder / file for file in files_of(name, readout)])
            print_accuracy(f"{name} {readout}", runs[readout])
        print(f"    content minus frozen head: {compare(runs['content'], runs['frozen'])}")
        print(f"    content minus full text:   {compare(runs['content'], runs['full_text'])}")
        print(f"    full text minus letter:    {compare(runs['full_text'], runs['letter'])}")
        print(f"    time: content {times[name]['content']} ms, full text {times[name]['text']} ms\n")


if __name__ == "__main__":
    options = read_options(__doc__, commands=("run", "time", "report"))
    if options.command == "run":
        run_plans(make_plans(), options)
    elif options.command == "time":
        torch.manual_seed(0)
        measure_time(options)
    else:
        report(options.results)
