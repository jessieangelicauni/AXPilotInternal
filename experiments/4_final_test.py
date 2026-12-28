"""Experiment 4: the main comparison again, with three new seeds and the closed test questions (Table 6 of the paper).

    python experiments/4_final_test.py run
    python experiments/4_final_test.py time
    python experiments/4_final_test.py report

It also trains full models with both readouts, to see whether option content helps only when layers are missing.
The models answer 6,164 test questions. The report stops if a run is missing, so nothing is opened too early.
Rules written before the runs: configs/confirm_content.json and configs/depth_contrast.json.
"""
import torch

from option_readout.experiment import Plan, empty_graphics_memory, make_readout, read_options, run_plans
from option_readout.models import let_attention_read_both_ways, load_model
from option_readout.results import compare, print_accuracy, read_runs, summarize_differences
from option_readout.settings import MODELS, read_config, read_json, write_json
from option_readout.timing import make_random_prompt, measure_in_turns, use_fast_programs

FINAL_TEST = read_config("confirm_content")
FULL_MODELS = read_config("depth_contrast")
FOLDER = "confirm_content"
SEEDS = FINAL_TEST["seeds"]
QUESTION_SIZES = ((1, 100), (1, 300), (16, 100))  # Questions at once, and tokens per question.


def split_name(name):
    """ "qwen3_1.7B_14" becomes "qwen3_1.7B" and 14 layers. """
    model, layers = name.rsplit("_", 1)
    return model, int(layers)


def files_of(name, readout):
    return [f"{FOLDER}/{name}_{readout}_s{seed}.json" for seed in SEEDS]


def make_plans():
    plans = []
    for config in (FINAL_TEST, FULL_MODELS):
        for place, seed in enumerate(SEEDS):
            for name, details in config["models"].items():
                model, layers = split_name(name)
                for readout in details["readouts"]:
                    plans.append(Plan(files_of(name, readout)[place], model, layers, readout, seed, use_test_questions=True,
                                      use_shared_tokenizer=True, save_weights=True))
    return plans


def measure_time(options):
    """Time from token numbers to option scores. Both readouts are timed in turns on the same loaded model."""
    results = {}
    for name in FINAL_TEST["models"]:
        if options.only not in name:
            continue
        model_key, layers = split_name(name)
        model, tokenizer, letter_patterns = load_model(model_key, layers, options.device)
        if MODELS[model_key]["reads_both_ways"]:
            let_attention_read_both_ways(model)
            if options.device == "cuda":
                use_fast_programs(model)
        readouts = {readout: make_readout(Plan("", model_key, layers, readout), model, tokenizer, letter_patterns)
                    for readout in ("letter", "content")}
        rows = []
        for questions_at_once, tokens in QUESTION_SIZES:
            option_ends = [tokens - 40, tokens - 30, tokens - 20, tokens - 10]
            prompts = [make_random_prompt(tokens, option_ends) for _ in range(questions_at_once)]
            times = measure_in_turns(model, {readout: (readouts[readout], prompts) for readout in readouts})
            rows.append({"batch": questions_at_once, "tokens": tokens, **times})
        results[name] = {"runs": rows}
        print(name, rows, flush=True)
        del model, readouts
        empty_graphics_memory()
    write_json(options.runs / FOLDER / "latency.json", results, indent=1)


def report_final_test(folder):
    times = read_json(folder / FOLDER / "latency.json")

    def milliseconds(name, readout):
        return times[name]["runs"][0][readout]["median_ms"]

    runs = {}
    for name, details in FINAL_TEST["models"].items():
        for readout in details["readouts"]:
            runs[name, readout] = read_runs([folder / file for file in files_of(name, readout)])
            print_accuracy(f"{name} {readout}", runs[name, readout], f" | {milliseconds(name, readout):.1f} ms")

    print("\nClaim 1, content minus letter on the same pruned model. Needed: 3 points, and a gain in every seed.")
    for name in ("qwen3.5_2B_12", *FINAL_TEST["repair"]):
        gain = compare(runs[name, "content"], runs[name, "letter"])
        print(f"  {name}: {gain}. {'Holds' if gain.is_clear_gain(at_least=3) else 'Fails'}")

    print("\nClaim 2, pruned model read by content against a smaller full model. Needed: at most 65% of the time.")
    for pruned, full in FINAL_TEST["speed"]:
        lead = compare(runs[pruned, "content"], runs[full, "letter"])
        share_of_time = milliseconds(pruned, "content") / milliseconds(full, "letter")
        holds = share_of_time <= 0.65 and lead.mean >= -1 and lead.low > -2
        print(f"  {pruned} minus {full}: {lead}. It takes {share_of_time:.0%} of the time. {'Holds' if holds else 'Fails'}")
    lead = compare(runs["qwen3.5_4B_12", "content"], runs["qwen3.5_2B_12", "content"])
    print(f"\nWith 12 layers each and read by content, Qwen3.5-4B minus Qwen3.5-2B: {lead}")


def report_full_models(folder):
    """Is the gain from option content larger in a pruned model than in a full one?"""
    names = sorted({name for pruned, full, _ in FULL_MODELS["contrasts"] for name in (pruned, full)})
    gains = {}
    print("\nContent minus letter:")
    for name in names:
        letter, content = (read_runs([folder / file for file in files_of(name, readout)]) for readout in ("letter", "content"))
        print_accuracy(f"{name} letter", letter)
        print_accuracy(f"{name} content", content)
        gains[name] = [one.accuracy - other.accuracy for one, other in zip(content, letter)]
        print(f"    {compare(content, letter)}")
        tasks = letter[0].tasks
    print("\nGain in the pruned model minus gain in the full model. Needed: 10 points, and more than 0 in every seed.")
    for pruned, full, explanation in FULL_MODELS["contrasts"]:
        extra_gain = [one - other for one, other in zip(gains[pruned], gains[full])]
        difference = summarize_differences(extra_gain, tasks)
        verdict = "Holds" if difference.is_clear_gain(at_least=10) else "Fails"
        print(f"  {pruned} against {full} ({explanation}): {difference}. {verdict}")


if __name__ == "__main__":
    options = read_options(__doc__, commands=("run", "time", "report"))
    if options.command == "run":
        run_plans(make_plans(), options)
    elif options.command == "time":
        torch.manual_seed(0)
        measure_time(options)
    else:
        report_final_test(options.results)
        report_full_models(options.results)
