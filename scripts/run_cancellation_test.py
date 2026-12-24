"""Train small negation heads on frozen features and apply the committed rule.

The default config tests double negation; configs/short_answer_test.json adds bare 응/아니 answers.
"""

import argparse
import json
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from korean_decision import cancellation, short_answers
from korean_decision.cancellation import encode, judge, train_head
from run_split_test import FILES


# Memilih bentuk kalimat: negasi ganda saja, atau ditambah jawaban 응/아니.
def get_forms(config):
    if "families" in config:
        return list(short_answers.ALL_SEEN), list(short_answers.FORMS), short_answers.make_items
    seen = list(cancellation.SEEN)
    return seen, seen + list(cancellation.HELD_OUT), cancellation.make_items


# Menghitung fitur sekali; backbone tidak pernah dilatih.
def load_features(source, config, models, device):
    path = str(Path(models) / source["name"].split("/")[1]) if models else snapshot_download(
        source["name"], revision=source["revision"], allow_patterns=FILES)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model, info = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, config["dtype"]), output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError("incomplete weights: " + str(info))
    model, result = model.to(device).eval(), {}
    for split, count in config["subjects_per_event"].items():
        items = get_forms(config)[2](split, count, config["data_seed"])
        result[split] = items, [x.to(device) for x in encode(model, tokenizer, items)]
        print(split, len(items), "encoded", flush=True)
    return result


# Memilih bentuk kalimat tertentu dari satu split.
def choose(split, forms):
    items, data = split
    keep = torch.tensor([n for n, item in enumerate(items) if item["form"] in forms])
    return [x[keep] for x in data]


# Menyusun jawaban benar/salah sebagai [event][form], dirata-ratakan atas nama orang.
@torch.no_grad()
def score(head, split, forms):
    items, (features, mask, _, labels) = split
    right = ((head(features, mask)[0] > 0) == (labels > 0.5)).float().tolist()
    table = [[[] for _ in forms] for _ in range(max(i["event"] for i in items) + 1)]
    for item, value in zip(items, right):
        table[item["event"]][forms.index(item["form"])].append(value)
    return [[sum(cell) / len(cell) for cell in row] for row in table]


# Learning rate dipilih per jenis head, lalu sepuluh seed dilatih dan dinilai sekali.
def run_model(source, config, arguments):
    splits = load_features(source, config, arguments.models, arguments.device)
    seen, every, _ = get_forms(config)
    train, validation = choose(splits["train"], seen), choose(splits["validation"], seen)
    train_all, validation_all = choose(splits["train"], every), choose(splits["validation"], every)
    rates, tables = {}, {}
    for kind in ("ordinary", "learned", "cancel"):
        losses = [sum(train_head(train, validation, kind, rate, seed, config)[1] for seed in config["tune_seeds"])
                  for rate in config["rates"]]
        rates[kind] = config["rates"][losses.index(min(losses))]
        print(kind, "validation losses", losses, flush=True)
    for arm in config["arms"]:
        # Akhiran _seen menandai acuan yang juga dilatih pada bentuk yang disembunyikan.
        kind = arm.removesuffix("_seen")
        data = (train_all, validation_all) if arm.endswith("_seen") else (train, validation)
        tables[arm] = [score(train_head(*data, kind, rates[kind], seed, config)[0], splits["test"], every) for seed in config["seeds"]]
        print(arm, "complete", flush=True)
    return dict(rates=rates, correct=tables)


# Menilai setiap model sekali; hasil lengkap tidak dihitung ulang.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cancellation_test.json")
    parser.add_argument("--run-dir", default="runs/cancellation_test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--models", help="local folder with the model folders")
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    config = json.loads(Path(arguments.config).read_text(encoding="utf-8"))
    folder = Path(arguments.run_dir)
    folder.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, source in config["models"].items():
        output = folder / (name + ".json")
        if not output.exists():
            output.write_text(json.dumps(run_model(source, config, arguments)) + "\n", encoding="utf-8")
        results[name] = json.loads(output.read_text(encoding="utf-8"))
    correct = {name: r["correct"] for name, r in results.items()}
    if "families" in config:
        items = short_answers.make_items("test", config["subjects_per_event"]["test"], config["data_seed"])
        rule = {form: [short_answers.count_rule(i) == bool(i["label"]) for i in items if i["form"] == form] for form in short_answers.FORMS}
        report = short_answers.judge_both(correct, {f: sum(v) / len(v) for f, v in rule.items()}, config)
    else:
        report = judge(correct, config)
    report["rates"] = {name: r["rates"] for name, r in results.items()}
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
