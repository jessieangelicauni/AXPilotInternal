"""Run tests A to D of negation composition on frozen features and apply the committed rules."""

import argparse
import gzip
import json
import time
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
from korean_decision.cancellation import TEST_EVENTS, encode, train_head
from korean_decision.composition import INNER, balanced, held_pairs, judge, make_items, training_rows
from korean_decision.double_negation import EVENTS
from korean_decision.gated_head import GatedHead, gated_loss
from korean_decision.short_answers import FRESH_EVENTS
from run_split_test import FILES

# Ablasi hanya dijalankan pada uji A dan memakai learning rate milik layer utama.
ONLY_A = ("cancel_free", "cancel_open")


# Kata kerja pengembangan berasal dari uji lama; uji akhir membaca daftar baru dari file.
def load_events(config):
    if config["events"] == "development":
        old = [e[1:] for e in EVENTS]
        return dict(train=old[:40] + TEST_EVENTS[:30], validation=old[40:] + TEST_EVENTS[30:], test=FRESH_EVENTS)
    lists = json.loads(Path(config["events"]).read_text(encoding="utf-8"))
    return {split: [tuple(e) for e in lists[split]] for split in config["amounts"]}


# Memuat backbone beku; encoder Korea dan model bahasa memakai kelas berbeda.
def load_backbone(source, config, arguments):
    path = str(Path(arguments.models) / source["name"].split("/")[1]) if arguments.models else snapshot_download(
        source["name"], revision=source["revision"], allow_patterns=FILES + source.get("files", []))
    kind = AutoModel if source.get("encoder") else AutoModelForCausalLM
    model, info = kind.from_pretrained(path, dtype=getattr(torch, config["dtype"]), output_loading_info=True)
    # Encoder boleh kehilangan pooler, karena head hanya memakai token.
    if [k for k in info["missing_keys"] if "pooler" not in k] or info["mismatched_keys"]:
        raise RuntimeError("incomplete weights: " + str(info))
    return AutoTokenizer.from_pretrained(path), model.to(arguments.device).eval()


# Membaca setiap teks sekali dengan backbone beku, lalu menyimpan fiturnya.
def load_features(name, source, config, arguments, folder):
    items = {split: make_items(events, config.get("names", {}).get(split, split), config["amounts"][split], f"{config['data_seed']}-{split}")
             for split, events in load_events(config).items()}
    cache = folder / (name + "_features.pt")
    if cache.exists():
        data = torch.load(cache, weights_only=True)
    else:
        tokenizer, model = load_backbone(source, config, arguments)
        data = {}
        begin = time.perf_counter()
        for split, rows in items.items():
            data[split] = encode(model, tokenizer, rows, dtype=torch.bfloat16)
            print(name, split, len(rows), "encoded", flush=True)
        torch.save(data, cache)
        # Waktu dan memori nyata dipakai untuk memperkirakan jam seluruh studi.
        count, seconds = sum(map(len, items.values())), time.perf_counter() - begin
        memory = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
        speed = dict(model=name, texts=count, seconds=round(seconds, 1), per_second=round(count / seconds, 1), peak_gib=memory,
                     device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")
        (folder / (name + "_speed.json")).write_text(json.dumps(speed) + "\n", encoding="utf-8")
        print(speed, flush=True)
    # Data training berada di GPU; data test yang besar dipindahkan sedikit demi sedikit saat dinilai.
    device = {split: arguments.device if split in ("train", "validation") else "cpu" for split in data}
    return items, {split: [x.to(device[split]) for x in values] for split, values in data.items()}


# Memilih baris sesuai aturan satu uji.
def pick(items, data, *rule):
    rows = torch.tensor(training_rows(items, *rule), device=data[0].device)
    return [x[rows] for x in data]


# Menghitung logit per potongan agar data test tidak memenuhi memori GPU.
@torch.no_grad()
def predict(head, data):
    device, rows = next(head.parameters()).device, []
    for begin in range(0, len(data[3]), 1024):
        rows += head(data[0][begin:begin + 1024].to(device), data[1][begin:begin + 1024].to(device))[0].tolist()
    return [round(x, 3) for x in rows]


# Menyusun daftar run; urutannya tetap sehingga run yang terputus dapat dilanjutkan.
def plan_runs(source, config):
    seeds, tests = config["seeds"][:source.get("seeds")], source.get("tests", ["A", "B", "C_talk", "C_text", "D"])
    arms, runs = [a for a in config["arms"] if a not in ONLY_A], []
    for test in tests:
        if test == "D":
            runs += [(f"D{count}/{arm}/0", arm, seed, ("D", 0, count, seed)) for count in config["example_counts"]
                     for arm in ("ordinary", "cancel") for seed in config["example_seeds"]]
        else:
            runs += [(f"{test}/{arm}/{fold}", arm, seed, (test, fold)) for arm in (list(config["arms"]) if test == "A" else arms)
                     for fold in range(4 if test == "B" else 1) for seed in seeds]
    return runs


# Menjalankan semua uji untuk satu model; logit test dan calibration disimpan untuk analisis kalibrasi.
def run_model(name, source, config, arguments, folder):
    items, data = load_features(name, source, config, arguments, folder)
    log = folder / (name + "_runs.jsonl")
    saved = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []

    # Hasil setiap head langsung ditulis agar tidak hilang bila laptop berhenti.
    def save(row):
        saved.append(row)
        with log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")

    # Melatih satu head dengan aturan pemilihan data milik uji itu.
    def fit(arm, rate, seed, rule):
        settings = dict(config, label_weight=0.0) if arm == "cancel_free" else config
        return train_head(pick(items["train"], data["train"], *rule), pick(items["validation"], data["validation"], *rule),
                          "cancel" if arm == "cancel_free" else arm, rate, seed, settings,
                          *((GatedHead, gated_loss) if config.get("head") == "gated" else ()))

    rates = next((row["rates"] for row in saved if "rates" in row), None)
    if rates is None:
        rates = {}
        for arm in [a for a in config["arms"] if a not in ONLY_A]:
            losses = [fit(arm, rate, 100, ("A",))[1] + fit(arm, rate, 100, ("B", 0))[1] for rate in config["rates"]]
            rates[arm] = config["rates"][losses.index(min(losses))]
        rates.update({arm: rates["cancel"] for arm in ONLY_A})
        save(dict(rates=rates))
        print(name, "rates", rates, flush=True)
    done = {(row["key"], row["seed"]) for row in saved if "key" in row}
    for key, arm, seed, rule in plan_runs(source, config):
        if (key, seed) not in done:
            begin = time.perf_counter()
            head = fit(arm, rates[arm], seed, rule)[0]
            row = dict(key=key, seed=seed, seconds=round(time.perf_counter() - begin, 1), test=predict(head, data["test"]))
            if "calibration" in data:
                row["calibration"] = predict(head, data["calibration"])
            save(row)
    print(name, "complete", flush=True)
    result = dict(rates=rates, logits={}, calibration={}, items={
        split: [{k: i[k] for k in ("group", "form", "event", "label")} for i in items[split]] for split in ("test", "calibration") if split in items})
    for row in saved:
        if "key" in row:
            result["logits"].setdefault(row["key"], []).append(row["test"])
            result["calibration"].setdefault(row["key"], []).append(row.get("calibration"))
    return result


# Mengubah logit menjadi balanced accuracy per seed dan kata kerja.
def score_model(result, config):
    items, tests, seen, examples = result["items"]["test"], {}, {}, {}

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
            # Uji E memakai head yang sama: dilatih pada dua negasi, dinilai pada dua melawan tiga negasi.
            tests.setdefault("E", {}).setdefault(arm, []).append(
                [balanced(items, r, "composed", "triple", held_pairs(int(fold)) | set(INNER)) for r in rows])
        elif test in ("C_talk", "C_text"):
            tests.setdefault(test, {})[arm] = talk if test == "C_talk" else text
        else:
            examples.setdefault(test[1:], {})[arm] = sum(map(sum, text)) / sum(map(len, text))
    # Skor uji B dan E adalah rata-rata empat fold untuk seed dan kata kerja yang sama.
    for name in ("B", "E"):
        if name in tests:
            tests[name] = {arm: [[sum(v) / len(v) for v in zip(*folds)] for folds in zip(*runs)] for arm, runs in tests[name].items()}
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
            # Fitur berukuran gigabyte dan dapat dibuat ulang, jadi tidak disimpan setelah model selesai.
            (folder / (name + "_features.pt")).unlink(missing_ok=True)
        result = json.loads(gzip.decompress(output.read_bytes()))
        scores[name], seen[name], examples[name] = score_model(result, config)
    report = dict(judge(scores, seen, config), seen_forms=seen, examples=examples)
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
