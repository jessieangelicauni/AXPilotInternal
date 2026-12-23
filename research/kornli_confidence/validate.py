"""Validate confidence threshold portability with two frozen Korean NLI backbones."""
import csv
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

from korean_decision.config import ModelConfig
from korean_decision.data import make_klue_rows
from korean_decision.empirical import CachedHead, build_cache, cached_batch, read_cache
from korean_decision.evaluation import fit_temperature, metrics
from korean_decision.records import manifest, read_records, reject_overlap
from korean_decision.screening import read_fitting_parts
from korean_decision.training import atomic_json, load_checkpoint, predict

ROOT = Path("runs/kornli_confidence_validation")
DEV = Path("runs/kornli_confidence_pilot/xnli.dev.ko.tsv")
CHECKPOINT = Path("runs/screening_gpu/klue/fraction_1/linear/lr_0.001_seed_42/best.pt")
KLUE = Path("data/klue_nli")
KORNLI_REVISION = "0df0fe7d496eb61b092e022e238c2230b29f1cbc"
ROBERTA_REVISION = "02f94ba5e3fcb7e2a58a390b8639b0fac974a8da"
HASHES = {
    "xnli.dev.ko.tsv": "821fb1c1c2e538ac2724a6132da36ffa379eb9a542ceb89243b3cf711377382c",
    "xnli.test.ko.tsv": "0db53cf8e182283a0d0404ec3fe1b15d1e29236d23d22082dc20d43067254b3e",
}
LABELS = {"entailment": 0, "neutral": 1, "contradiction": 2}


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def load_kornli(path, split):
    if checksum(path) != HASHES[path.name]:
        raise ValueError(f"Unexpected KorNLI data revision: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))
    labels = defaultdict(set)
    def pair_key(row):
        return normalize(row["sentence1"]), normalize(row["sentence2"])
    for row in rows:
        labels[pair_key(row)].add(row["gold_label"])
    inputs = [
        dict(premise=row["sentence1"], hypothesis=row["sentence2"],
             label=LABELS[row["gold_label"]], guid=f"kornli-{split}-{i}")
        for i, row in enumerate(rows) if len(labels[pair_key(row)]) == 1
    ]
    converted = make_klue_rows(
        inputs, dict(folder="kornli", revision=KORNLI_REVISION,
                     license="see upstream repository", repo="kakaobrain/kor_nlu"), split
    )
    for row in converted:
        row["id"] = row["id"].removeprefix("klue_nli:")
    return converted, len(rows) - len(converted)


def balanced(rows, per_class, forbidden):
    pool = list(rows)
    Random(31415).shuffle(pool)
    seen = set(forbidden)
    counts = Counter()
    sample = []
    for row in pool:
        group, label = row["group_id"], row["target"]
        if group in seen or counts[label] >= per_class:
            continue
        seen.add(group)
        counts[label] += 1
        sample.append(row)
    if counts != dict.fromkeys(range(3), per_class):
        raise ValueError(f"Insufficient distinct premises: {counts}")
    return sample


def prepare():
    fitting = read_fitting_parts(KLUE)
    train, old_selection = fitting["train"], fitting["selection"]
    fit_groups = {r["group_id"] for r in train + old_selection}
    klue = {
        "calibration": balanced(read_records(KLUE / "calibration.jsonl", split="calibration"),
                                200, fit_groups),
        "test": balanced(read_records(KLUE / "test.jsonl", split="test"), 250, fit_groups),
    }
    kor_dev, dev_conflicts = load_kornli(DEV, "calibration")
    kor_test, test_conflicts = load_kornli(ROOT / "xnli.test.ko.tsv", "test")
    source_groups = fit_groups | {r["group_id"] for rows in klue.values() for r in rows}
    # Preserve target evaluation independence from the entire previously opened dev split.
    kornli = {
        "calibration": balanced(kor_dev, 200, source_groups),
        "test": balanced(kor_test, 250, source_groups | {r["group_id"] for r in kor_dev}),
    }
    all_splits = dict(fitting)
    for domain, partitions in (("klue", klue), ("kornli", kornli)):
        for split, rows in partitions.items():
            key = f"{domain}_{split}"
            all_splits[key] = [dict(r, split=key) for r in rows]
    manifest(all_splits)
    protocol = dict(
        intent="new labeled evaluation splits independent of training and calibration; not preregistered",
        primary="coverage change after applying KLUE temperature and fixed source threshold to KorNLI",
        secondary="accuracy on answered examples; equal-coverage accuracy; calibration and NLL",
        sampling="one example per premise; 200 per class calibration, 250 per class evaluation; seed 31415",
        source_rule="fit temperature on KLUE calibration; choose median maximum probability",
        target_reference="fit target temperature and median threshold using KorNLI dev exclusively",
        qwen_checkpoint=checksum(CHECKPOINT), roberta_revision=ROBERTA_REVISION,
        roberta_linear="same 20000 KLUE examples, first token, feature standardization, 0.01 L2, LBFGS max 100",
        kornli_revision=KORNLI_REVISION, kornli_file_sha256=HASHES,
        kornli_conflicting_rows_excluded=dict(dev=dev_conflicts, test=test_conflicts),
        data=dict(train=manifest({"train": train})["train"]["digest"],
                  klue=manifest(klue), kornli=manifest(kornli)),
    )
    p = ROOT / "protocol.json"
    if p.exists() and json.loads(p.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Validation protocol differs from the saved copy")
    atomic_json(p, protocol)
    return train, {"klue": klue, "kornli": kornli}


def qwen_labels(data):
    checkpoint = load_checkpoint(CHECKPOINT)
    output = {}
    for domain, partitions in data.items():
        reject_overlap(partitions["calibration"] + partitions["test"], checkpoint["data"])
        folder = ROOT / ("qwen_" + domain)
        build_cache(folder, partitions, device="cuda", batch_size=8)
        index, cache, weights = read_cache(folder, partitions)
        if not torch.equal(weights, checkpoint["model"]["answer_weights"]):
            raise ValueError("Readout label weights differ")
        model = CachedHead(ModelConfig(**index["model_config"]), weights, "linear")
        model.load_state_dict(checkpoint["model"], strict=True)
        model.to("cuda").eval()
        def batch(rows):
            return cached_batch(rows, cache, len(weights))
        for split, rows in partitions.items():
            output[f"{domain}_{split}"] = predict(model, rows, batch, device="cuda", batch_size=16)
    return output


def roberta_labels(train, data):
    path = snapshot_download("klue/roberta-base", revision=ROBERTA_REVISION,
                             cache_dir="artifacts/roberta_cache", local_files_only=True,
                             allow_patterns=["config.json", "*.safetensors", "tokenizer*", "vocab.txt", "special_tokens_map.json"])
    tokenizer = AutoTokenizer.from_pretrained(path)
    encoder = AutoModel.from_pretrained(path, use_safetensors=True).to("cuda").eval()
    marker = train[0]["question"].split(": ", 1)[0] + ": "
    def vectorize(rows, name):
        cutoff = encoder.config.max_position_embeddings - 2
        print("Encoding RoBERTa", name, len(rows), flush=True)
        chunks = []
        for start in range(0, len(rows), 32):
            part = rows[start:start + 32]
            if not all(r["question"].startswith(marker) for r in part):
                raise ValueError("Unexpected hypothesis prefix")
            tokens = tokenizer([r["state"] for r in part],
                               [r["question"].removeprefix(marker) for r in part],
                               padding=True, truncation=False, return_token_type_ids=False, return_tensors="pt")
            if tokens["input_ids"].min() < 0 or tokens["input_ids"].max() >= encoder.config.vocab_size:
                raise ValueError("RoBERTa tokenizer IDs exceed model vocabulary")
            tokens = tokens.to("cuda")
            if tokens["input_ids"].shape[1] > cutoff:
                raise ValueError("Input exceeds RoBERTa position limit")
            with torch.inference_mode():
                chunks.append(encoder(**tokens).last_hidden_state[:, 0].cpu())
        return torch.cat(chunks)
    # Train a deterministic regularized multinomial linear probe on the same KLUE rows.
    torch.manual_seed(31415)
    x = vectorize(train, "train")
    center, scale = x.mean(0), x.std(0).clamp_min(0.01)
    x = ((x - center) / scale).cuda()
    y = torch.tensor([r["target"] for r in train], device="cuda")
    head = torch.nn.Linear(x.shape[1], 3).cuda()
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=100, line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(head(x), y) + 0.005 * head.weight.square().sum()
        loss.backward()
        return loss
    optimizer.step(closure)
    torch.save(dict(head=head.cpu().state_dict(), center=center, scale=scale), ROOT / "roberta_head.pt")
    output = {}
    for domain, partitions in data.items():
        for split, rows in partitions.items():
            key = f"{domain}_{split}"
            feats = vectorize(rows, key)
            with torch.inference_mode():
                logits = head((feats - center) / scale)
            output[key] = [dict(id=r["id"], target=r["target"], logits=logit)
                           for r, logit in zip(rows, logits.tolist())]
    return output


def probabilities(rows, temperature):
    p = torch.tensor([r["logits"] for r in rows], dtype=torch.float64).div(temperature).softmax(-1)
    confidence, predicted = p.max(-1)
    correct = predicted.numpy() == np.array([r["target"] for r in rows])
    return confidence.numpy(), correct


def evaluate(raw):
    def calibrate(rows):
        temp = fit_temperature([r["logits"] for r in rows], [r["target"] for r in rows])
        conf, _ = probabilities(rows, temp)
        return temp, float(np.sort(conf)[len(conf) // 2])
    source, target = calibrate(raw["klue_calibration"]), calibrate(raw["kornli_calibration"])
    def assess(rows, calibration):
        t, threshold = calibration
        conf, correct = probabilities(rows, t)
        accepted = conf >= threshold
        half = np.argsort(-conf, kind="stable")[:len(rows) // 2]
        m = metrics([r["logits"] for r in rows], [r["target"] for r in rows], temperature=t)
        return dict(n=len(rows), accuracy=m["accuracy"], nll=m["nll"], ece=m["ece"],
                    answered=int(accepted.sum()), coverage=float(accepted.mean()),
                    correct_answered=int((correct & accepted).sum()),
                    accuracy_answered=float(correct[accepted].mean()) if accepted.any() else None,
                    accuracy_top_half=float(correct[half].mean()))
    klue, kornli = raw["klue_test"], raw["kornli_test"]
    return dict(source_temperature=source[0], source_threshold=source[1],
                target_temperature=target[0], target_threshold=target[1],
                klue_raw=assess(klue, (1., 0.)),
                kornli_raw=assess(kornli, (1., 0.)),
                klue_transferred=assess(klue, source),
                kornli_transferred=assess(kornli, source),
                kornli_local_reference=assess(kornli, target))


def main():
    torch.set_num_threads(4)
    train, data = prepare()
    print("Protocol saved; disjoint, label-balanced splits verified.", flush=True)
    results = {}
    for name, scorer in (("qwen", lambda: qwen_labels(data)), ("roberta", lambda: roberta_labels(train, data))):
        path = ROOT / f"{name}_predictions.json"
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
        else:
            raw = scorer()
            atomic_json(path, raw)
        for domain, partitions in data.items():
            for split, rows in partitions.items():
                assert [r["id"] for r in raw[f"{domain}_{split}"]] == [r["id"] for r in rows]
        results[name] = evaluate(raw)
        atomic_json(ROOT / "results.json", results)
        print(name, json.dumps(results[name]), flush=True)


if __name__ == "__main__":
    main()
