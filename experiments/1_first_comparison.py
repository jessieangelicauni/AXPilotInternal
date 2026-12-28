"""Experiment 1: letter against option content, for pruned and full Qwen models (Tables 3 and 4 of the paper).

    python experiments/1_first_comparison.py run
    python experiments/1_first_comparison.py report

One training run per model. The models answer the 3,310 validation questions.
Rules written before the runs: configs/content_readout.json, configs/content_readout_qwen3.json,
configs/size_and_cut.json and configs/half_depth.json.
"""
from option_readout.experiment import Plan, read_options, run_plans
from option_readout.results import compare, print_accuracy, read_runs

LETTER_FILES = {
    ("qwen3.5_0.8B", 24): "two_way/attention_s0.json",
    ("qwen3.5_2B", 12): "size_and_cut/2B_12_s0.json",
    ("qwen3.5_2B", 16): "size_and_cut/2B_16_s0.json",
    ("qwen3.5_4B", 8): "size_and_cut/4B_8_s0.json",
    ("qwen3.5_4B", 12): "size_and_cut/4B_12_s0.json",
    ("qwen3_0.6B", 14): "half_depth/0.6B_14_s0.json",
    ("qwen3_0.6B", 28): "half_depth/0.6B_28_s0.json",
    ("qwen3_1.7B", 10): "half_depth/1.7B_10_s0.json",
    ("qwen3_1.7B", 14): "half_depth/1.7B_14_s0.json",
    ("qwen3_1.7B", 21): "half_depth/1.7B_21_s0.json",
    ("qwen3_1.7B", 28): "half_depth/1.7B_28_s0.json",
}
CONTENT_FILES = {
    ("qwen3_1.7B", 14): "content_qwen3/1.7B_14_s0.json",
    ("qwen3.5_4B", 8): "content_readout/4B_8_s0.json",
    ("qwen3.5_4B", 12): "content_readout/4B_12_s0.json",
    ("qwen3.5_2B", 12): "content_readout/2B_12_s0.json",
    ("qwen3_0.6B", 28): "content_qwen3/0.6B_28_s0.json",
    ("qwen3.5_0.8B", 24): "content_readout/0.8B_24_s0.json",
}


def make_plans():
    plans = []
    for readout, files in (("letter", LETTER_FILES), ("content", CONTENT_FILES)):
        for (model, layers), file in files.items():
            plans.append(Plan(file, model, layers, readout))
    return plans


def report(folder):
    letter = {model: read_runs([folder / file]) for model, file in LETTER_FILES.items()}
    content = {model: read_runs([folder / file]) for model, file in CONTENT_FILES.items()}
    for readout, all_runs in (("letter", letter), ("content", content)):
        for (model, layers), runs in all_runs.items():
            print_accuracy(f"{model}, {layers} layers, {readout}", runs)
    print("\nContent minus letter on the same model:")
    for model, layers in content:
        print(f"  {model}, {layers} layers: {compare(content[model, layers], letter[model, layers])}")
    print("\nPruned Qwen3-1.7B read by content, minus full Qwen3-0.6B read by letter:")
    print(f"  {compare(content['qwen3_1.7B', 14], letter['qwen3_0.6B', 28])}")


if __name__ == "__main__":
    options = read_options(__doc__)
    if options.command == "run":
        run_plans(make_plans(), options)
    else:
        report(options.results)
