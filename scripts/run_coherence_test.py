"""Run the no-training coherence stop test; resumable per model and task."""

import argparse
import json
from pathlib import Path
import random
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from korean_decision.coherence import ask, judge, linked_questions
from korean_decision.prompts import make_prompt
from run_split_test import FILES, load_rows

SOURCE = {"ynat": "title", "nli": "premise", "boolq": "paragraph", "wic": "word", "copa": "premise"}


# Memilih contoh yang sama untuk kedua model, satu contoh per sumber teks.
def choose(rows, task, tokenizer, config):
    order = list(range(len(rows)))
    random.Random(f"{config['item_seed']}-{task}").shuffle(order)
    seen, chosen = set(), []
    for index in order:
        source = rows[index][SOURCE[task]]
        state, original, paraphrases, linked = linked_questions(task, rows[index])
        prompts = [make_prompt(state, t, o) for t, o, _ in [original, *paraphrases, *linked] if len(set(o)) == len(o)]
        if source in seen or len(prompts) != 1 + len(paraphrases) + len(linked):
            continue
        if max(len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts) <= config["max_tokens"]:
            seen.add(source)
            chosen.append(index)
        if len(chosen) == config["items_per_task"]:
            return chosen
    raise ValueError("not enough short items for " + task)


# Menilai semua pertanyaan, lalu menerapkan aturan bila kedua model lengkap.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/coherence_test.json")
    parser.add_argument("--run-dir", default="runs/coherence_test")
    parser.add_argument("--model", action="append")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--models", help="local folder with the model folders")
    parser.add_argument("--data", help="local folder with the train files")
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    config = json.loads(Path(arguments.config).read_text(encoding="utf-8"))
    folder = Path(arguments.run_dir)
    folder.mkdir(parents=True, exist_ok=True)
    for name in arguments.model or config["models"]:
        source = config["models"][name]
        path = str(Path(arguments.models) / source["name"].split("/")[1]) if arguments.models else snapshot_download(
            source["name"], revision=source["revision"], allow_patterns=FILES)
        tokenizer = AutoTokenizer.from_pretrained(path)
        model, info = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, config["dtype"]), output_loading_info=True)
        if info["missing_keys"] or info["mismatched_keys"]:
            raise RuntimeError("incomplete weights: " + str(info))
        model = model.to(arguments.device).eval()
        for task in config["tasks"]:
            output = folder / f"{name}-{task}.jsonl"
            done = len(output.read_text(encoding="utf-8").splitlines()) if output.exists() else 0
            rows = load_rows(task, arguments.data)
            with output.open("a", encoding="utf-8") as stream:
                for index in choose(rows, task, tokenizer, config)[done:]:
                    state, original, paraphrases, linked = linked_questions(task, rows[index])
                    questions = [original, *paraphrases, *linked]
                    scores, cut = ask(model, tokenizer, state, questions), 1 + len(paraphrases)
                    stream.write(json.dumps(dict(
                        model=name, task=task, row=index, label=int(rows[index]["label"]),
                        logits=dict(single=scores[:1], paraphrase=scores[1:cut], linked=scores[cut:]),
                        relations=dict(single=[original[2]], paraphrase=[q[2] for q in paraphrases],
                                       linked=[q[2] for q in linked]))) + "\n")
                    stream.flush()
            print(name, task, "complete", flush=True)
        del model
    records = [json.loads(line) for m in config["models"] for t in config["tasks"]
               if (folder / f"{m}-{t}.jsonl").exists()
               for line in (folder / f"{m}-{t}.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(records) == len(config["models"]) * len(config["tasks"]) * config["items_per_task"]:
        report = judge(records, config)
        (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
