"""Run tests A to D of negation composition on frozen features and apply the committed rules."""

import argparse
import gzip
import json
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from korean_decision.cancellation import TEST_EVENTS, encode, train_head
from korean_decision.composition import balanced, held_pairs, judge, make_items, training_rows
from korean_decision.double_negation import EVENTS
from korean_decision.short_answers import FRESH_EVENTS
from run_split_test import FILES


# Kata kerja pengembangan berasal dari uji lama; uji akhir membaca daftar baru dari file.
def load_events(config):
    if config["events"] == "development":
        old = [e[1:] for e in EVENTS]
        return dict(train=old[:40] + TEST_EVENTS[:30], validation=old[40:] + TEST_EVENTS[30:], test=FRESH_EVENTS)
    lists = json.loads(Path(config["events"]).read_text(encoding="utf-8"))
    return {split: [tuple(e) for e in lists[split]] for split in ("train", "validation", "test")}


# Membaca setiap teks sekali dengan backbone beku, lalu menyimpan fiturnya.
def load_features(name, source, config, arguments, folder):
    items = {split: make_items(events, split, config["amounts"][split], f"{config['data_seed']}-{split}")
             for split, events in load_events(config).items()}
    cache = folder / (name + "_features.pt")
    if cache.exists():
        data = torch.load(cache, weights_only=True)
    else:
        path = str(Path(arguments.models) / source["name"].split("/")[1]) if arguments.models else snapshot_download(
            source["name"], revision=source["revision"], allow_patterns=FILES)
        tokenizer = AutoTokenizer.from_pretrained(path)
        model, info = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, config["dtype"]), output_loading_info=True)
        if info["missing_keys"] or info["mismatched_keys"]:
            raise RuntimeError("incomplete weights: " + str(info))
        model, data = model.to(arguments.device).eval(), {}
        for split, rows in items.items():
            data[split] = encode(model, tokenizer, rows)
            print(name, split, len(rows), "encoded", flush=True)
        torch.save(data, cache)
    return items, {split: [x.to(arguments.device) for x in values] for split, values in data.items()}


# Memilih baris sesuai aturan satu uji.
def pick(items, data, *rule):
    rows = torch.tensor(training_rows(items, *rule), device=data[0].device)
    return [x[rows] for x in data]


# Menjalankan semua uji untuk satu model; setiap logit test disimpan untuk analisis kalibrasi.
def run_model(name, source, config, arguments, folder):
    items, data = load_features(name, source, config, arguments, folder)
    arms = [a for a in config["arms"] if a != "cancel_free"]

    # Melatih satu head lalu menghitung logit seluruh teks test.
    def run(arm, rate, seed, *rule, score=True):
        settings = dict(config, label_weight=0.0) if arm == "cancel_free" else config
        head, loss = train_head(pick(items["train"], data["train"], *rule), pick(items["validation"], data["validation"], *rule),
                                "cancel" if arm == "cancel_free" else arm, rate, seed, settings)
        if not score:
            return loss
        with torch.no_grad():
            return [round(x, 3) for x in head(*data["test"][:2])[0].tolist()]

    rates = {}
    for arm in arms:
        losses = [run(arm, rate, 100, "A", score=False) + run(arm, rate, 100, "B", 0, score=False) for rate in config["rates"]]
        rates[arm] = config["rates"][losses.index(min(losses))]
    rates["cancel_free"] = rates["cancel"]
    print(name, "rates", rates, flush=True)
    logits = {}
    for test, folds in (("A", 1), ("B", 4), ("C_talk", 1), ("C_text", 1)):
        for arm in list(config["arms"]) if test == "A" else arms:
            for fold in range(folds):
                logits[f"{test}/{arm}/{fold}"] = [run(arm, rates[arm], seed, test, fold) for seed in config["seeds"]]
        print(name, test, "complete", flush=True)
    for count in config["example_counts"]:
        for arm in ("ordinary", "cancel"):
            logits[f"D{count}/{arm}/0"] = [run(arm, rates[arm], seed, "D", 0, count, seed) for seed in config["example_seeds"]]
    return dict(rates=rates, logits=logits, items=[{k: i[k] for k in ("group", "form", "event", "label")} for i in items["test"]])


# Mengubah logit menjadi balanced accuracy per seed dan kata kerja.
def score_model(result, config):
    items, tests, seen, examples = result["items"], {}, {}, {}

    # Jawaban dianggap "ya" bila logit positif.
    def right(row):
        return [(x > 0) == bool(i["label"]) for x, i in zip(row, items)]

    for key, runs in result["logits"].items():
        test, arm, fold = key.split("/")
        rows = [right(row) for row in runs]
        text = [balanced(items, r, "composed", "matched", held_pairs(int(fold)) if test == "B" else None) for r in rows]
        talk = [balanced(items, r, "talk_composed", "talk_matched") for r in rows]
        if test == "A":
            tests.setdefault("A_text", {})[arm], tests.setdefault("A_talk", {})[arm] = text, talk
            known = [[v for v, i in zip(r, items) if i["group"] in ("one", "talk_one")] for r in rows]
            seen[arm] = sum(map(sum, known)) / sum(map(len, known))
        elif test == "B":
            tests.setdefault("B", {}).setdefault(arm, []).append(text)
        elif test in ("C_talk", "C_text"):
            tests.setdefault(test, {})[arm] = talk if test == "C_talk" else text
        else:
            examples.setdefault(test[1:], {})[arm] = sum(map(sum, text)) / sum(map(len, text))
    # Skor uji B adalah rata-rata empat fold untuk seed dan kata kerja yang sama.
    tests["B"] = {arm: [[sum(v) / len(v) for v in zip(*folds)] for folds in zip(*runs)] for arm, runs in tests["B"].items()}
    return tests, seen, examples


# Model yang sudah selesai tidak dihitung ulang.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/composition_dev.json")
    parser.add_argument("--run-dir", default="runs/composition_dev")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--models", help="local folder with the model folders")
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    config = json.loads(Path(arguments.config).read_text(encoding="utf-8"))
    folder = Path(arguments.run_dir)
    folder.mkdir(parents=True, exist_ok=True)
    scores, seen, examples = {}, {}, {}
    for name, source in config["models"].items():
        output = folder / (name + ".json.gz")
        if not output.exists():
            result = run_model(name, source, config, arguments, folder)
            output.write_bytes(gzip.compress(json.dumps(result).encode(), mtime=0))
        result = json.loads(gzip.decompress(output.read_bytes()))
        scores[name], seen[name], examples[name] = score_model(result, config)
    report = dict(judge(scores, seen, config), seen_forms=seen, examples=examples)
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
