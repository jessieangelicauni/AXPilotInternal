"""Exploratory Korean NLI confidence transfer with one frozen KLUE head."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from random import Random
import unicodedata

import torch

from korean_decision.config import ModelConfig
from korean_decision.data import make_klue_rows
from korean_decision.empirical import CachedHead, build_cache, cached_batch, read_cache
from korean_decision.evaluation import fit_temperature, metrics
from korean_decision.records import reject_overlap
from korean_decision.training import atomic_json, load_checkpoint, predict

ROOT = Path("runs/kornli_confidence_pilot")
REV = "0df0fe7d496eb61b092e022e238c2230b29f1cbc"
SOURCE = ROOT / "xnli.dev.ko.tsv"
SHA = "821fb1c1c2e538ac2724a6132da36ffa379eb9a542ceb89243b3cf711377382c"
CHECKPOINT = Path("runs/screening_gpu/klue/fraction_1/linear/lr_0.001_seed_42")
LABELS = {"entailment": 0, "neutral": 1, "contradiction": 2}


def balanced_splits(rows, count_per_label=100):
    """Build two disjoint balanced sets, with one example per premise overall."""
    shuffled = list(rows)
    Random(42).shuffle(shuffled)
    groups = set()
    splits = []
    for _ in range(2):
        counts = Counter()
        selected = []
        for row in shuffled:
            label = row["target"]
            if row["group_id"] in groups or counts[label] >= count_per_label:
                continue
            counts[label] += 1
            groups.add(row["group_id"])
            selected.append(row)
        assert counts == dict.fromkeys(range(3), count_per_label), counts
        splits.append(selected)
    return splits


def temperature_for(rows):
    return fit_temperature([r["logits"] for r in rows], [r["target"] for r in rows])


def confidence(rows, temperature):
    probabilities = torch.tensor([r["logits"] for r in rows]).div(temperature).softmax(-1)
    return probabilities.max(-1).values


def assess(rows, temperature, threshold):
    outputs = metrics([r["logits"] for r in rows], [r["target"] for r in rows], temperature=temperature)
    keep = confidence(rows, temperature) >= threshold
    correct = torch.tensor([r["prediction"] == r["target"] for r in rows])
    return dict(
        n=len(rows), accuracy=outputs["accuracy"], nll=outputs["nll"], ece=outputs["ece"],
        answered=int(keep.sum()), coverage=float(keep.float().mean()),
        answered_accuracy=float(correct[keep].float().mean()) if keep.any() else None,
    )


def answered_at_half(rows, temperature):
    order = torch.argsort(confidence(rows, temperature), descending=True, stable=True)
    selected = order[: len(rows) // 2].tolist()
    return dict(answered=len(selected), accuracy=sum(
        rows[i]["prediction"] == rows[i]["target"] for i in selected
    ) / len(selected))


def main():
    torch.set_num_threads(4)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SHA
    with SOURCE.open(encoding="utf-8-sig", newline="") as file:
        raw = list(csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE))
    def signature(row):
        return tuple(" ".join(unicodedata.normalize("NFC", row[key]).split())
                     for key in ("sentence1", "sentence2"))

    labels_by_pair = defaultdict(set)
    for row in raw:
        labels_by_pair[signature(row)].add(row["gold_label"])
    consistent = [r for r in raw if len(labels_by_pair[signature(r)]) == 1]
    excluded_conflicting_rows = len(raw) - len(consistent)
    rows = make_klue_rows(
        [dict(premise=r["sentence1"], hypothesis=r["sentence2"], label=LABELS[r["gold_label"]],
              guid=f"kornli-dev-{i}") for i, r in enumerate(consistent)],
        dict(folder="kornli", revision=REV, license="see upstream repository", repo="kakaobrain/kor_nlu"),
        "selection",
    )
    for row in rows:
        row["id"] = row["id"].removeprefix("klue_nli:")
    target_cal, target_eval = balanced_splits(rows)
    checkpoint = load_checkpoint(CHECKPOINT / "best.pt")
    reject_overlap(target_cal + target_eval, checkpoint["data"])
    target_parts = {"calibration": [dict(r, split="calibration") for r in target_cal],
                    "test": [dict(r, split="test") for r in target_eval]}
    build_cache(ROOT / "kornli_dev_features", target_parts, device="cuda")
    index, cache, weights = read_cache(ROOT / "kornli_dev_features", target_parts)
    assert torch.equal(weights, checkpoint["model"]["answer_weights"])
    model = CachedHead(ModelConfig(**index["model_config"]), weights, "linear")
    model.load_state_dict(checkpoint["model"])
    model.to("cuda").eval()
    def batch(batch_rows):
        return cached_batch(batch_rows, cache, len(weights))
    target_cal = predict(model, target_cal, batch, device="cuda", batch_size=8)
    target_eval = predict(model, target_eval, batch, device="cuda", batch_size=8)

    source = json.loads((CHECKPOINT / "selection_report.json").read_text(encoding="utf-8"))
    source_cal, source_eval = balanced_splits(source["predictions"])
    temperature = temperature_for(source_cal)
    threshold = float(confidence(source_cal, temperature).sort().values[150])
    local_temperature = temperature_for(target_cal)
    result = dict(
        scope="exploratory only; KLUE selection previously used for checkpoint selection; KorNLI dev only",
        kornli_dev_excluded_conflicting_label_rows=excluded_conflicting_rows,
        seed=42, kornli_dev_revision=REV, kornli_dev_sha256=SHA,
        checkpoint_sha256=source["checkpoint_sha256"], temperature=temperature,
        threshold_for_50_percent_source_calibration_coverage=threshold,
        klue_raw=assess(source_eval, 1.0, 0.0),
        klue_calibrated=assess(source_eval, temperature, threshold),
        kornli_raw=assess(target_eval, 1.0, 0.0),
        kornli_transferred=assess(target_eval, temperature, threshold),
        kornli_local_calibration_reference=assess(target_eval, local_temperature, threshold),
        kornli_local_temperature=local_temperature,
        matched_50_percent_coverage=dict(
            klue=answered_at_half(source_eval, temperature),
            kornli=answered_at_half(target_eval, temperature),
            kornli_local_temperature=answered_at_half(target_eval, local_temperature),
        ),
        sample_ids=dict(klue_cal=[r["id"] for r in source_cal], klue_eval=[r["id"] for r in source_eval],
                        kornli_cal=[r["id"] for r in target_cal], kornli_eval=[r["id"] for r in target_eval]),
    )
    atomic_json(ROOT / "results.json", result)
    print(json.dumps({k:v for k,v in result.items() if k != "sample_ids"}, indent=2))


if __name__ == "__main__":
    main()
