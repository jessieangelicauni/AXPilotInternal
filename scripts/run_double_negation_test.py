"""Run the no-training double-negation stop test and print the decision."""

import argparse
import json
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from korean_decision.coherence import ask
from korean_decision.double_negation import EVENTS, FORMS, judge, questions
from run_split_test import FILES


# Menilai semua kalimat per model; run yang terputus dilanjutkan.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/double_negation_test.json")
    parser.add_argument("--run-dir", default="runs/double_negation_test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--models", help="local folder with the model folders")
    parser.add_argument("--model", action="append")
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    config = json.loads(Path(arguments.config).read_text(encoding="utf-8"))
    folder = Path(arguments.run_dir)
    folder.mkdir(parents=True, exist_ok=True)
    for name in arguments.model or config["models"]:
        source, output = config["models"][name], folder / (name + ".jsonl")
        done = len(output.read_text(encoding="utf-8").splitlines()) if output.exists() else 0
        if done == len(EVENTS):
            continue
        path = str(Path(arguments.models) / source["name"].split("/")[1]) if arguments.models else snapshot_download(
            source["name"], revision=source["revision"], allow_patterns=FILES)
        tokenizer = AutoTokenizer.from_pretrained(path)
        model, info = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, config["dtype"]), output_loading_info=True)
        if info["missing_keys"] or info["mismatched_keys"]:
            raise RuntimeError("incomplete weights: " + str(info))
        model = model.to(arguments.device).eval()
        with output.open("a", encoding="utf-8") as stream:
            for number, event in list(enumerate(EVENTS))[done:]:
                rows = []
                for form in FORMS:
                    items = questions(event, form)
                    scores = ask(model, tokenizer, items[0][1], [(q, o, None) for _, _, q, o, _ in items])
                    rows += [dict(model=name, event=number, form=form, format=item[0], gold=item[4], logits=s)
                             for item, s in zip(items, scores)]
                # Satu baris per peristiwa agar run yang terputus dapat dilanjutkan.
                stream.write(json.dumps(rows) + "\n")
                stream.flush()
        print(name, "complete", flush=True)
        del model
    paths = [folder / (name + ".jsonl") for name in config["models"]]
    lines = [line for p in paths if p.exists() for line in p.read_text(encoding="utf-8").splitlines()]
    if len(lines) == len(paths) * len(EVENTS):
        report = judge([row for line in lines for row in json.loads(line)], config)
        (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
