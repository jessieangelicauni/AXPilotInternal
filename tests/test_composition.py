"""Sentence labels, training filters and the decision rule of the equal-data tests."""

import json
from pathlib import Path
import torch
from korean_decision.cancellation import NegationHead
from korean_decision.composition import PAIRS, WORDS, balanced, forms_for, held_pairs, judge, make_items, training_rows
from korean_decision.short_answers import FRESH_EVENTS

CONFIG = json.loads(Path("configs/composition_dev.json").read_text(encoding="utf-8"))
ITEMS = make_items(FRESH_EVENTS, "test", {g: None for g in ("one", "composed", "matched", "triple", "talk_one", "talk_composed", "talk_matched")}, 0)


# Label mengikuti paritas; setiap teks "ya" dan pasangannya sama-sama memuat dua kata negasi.
def test_labels():
    for item in ITEMS:
        words = [item["text"][a:b] for a, b in item["spans"]]
        assert all(w in WORDS for w in words) and item["label"] == (len(words) + 1) % 2
        assert "[" not in item["text"] and "{" not in item["text"]
        relevant = {"composed": 2, "talk_composed": 2, "matched": 1, "talk_matched": 1, "triple": 3}
        assert len(words) == relevant.get(item["group"], len(words)) and len(words) <= 3
        if item["group"] in ("one", "talk_one"):
            assert len(words) <= 1
    assert len([f for f in forms_for(FRESH_EVENTS[0]) if f[0] == "composed"]) == len(PAIRS) == 16


# Uji A tidak pernah melihat dua negasi relevan; uji B menahan empat pasangan yang berbeda per fold.
def test_training_filters():
    def groups(*rule):
        return {(ITEMS[n]["group"], ITEMS[n]["form"]) for n in training_rows(ITEMS, *rule)}

    assert not {g for g, _ in groups("A")} & {"composed", "talk_composed", "triple"}
    folds = [held_pairs(k) for k in range(4)]
    assert len(set.union(*folds)) == 16 and all(len(f) == 4 for f in folds)
    for k in range(4):
        used = groups("B", k)
        assert not {(g, p) for g in ("composed", "matched") for p in folds[k]} & used
        assert sum(g == "composed" for g, _ in used) == 12 and ("talk_composed", "neg_no") not in used
    assert "composed" in {g for g, _ in groups("C_talk")} and "talk_composed" not in {g for g, _ in groups("C_talk")}
    assert "talk_composed" in {g for g, _ in groups("C_text")} and "composed" not in {g for g, _ in groups("C_text")}
    assert len(training_rows(ITEMS, "D", 0, 8, 1)) == len(training_rows(ITEMS, "A")) + 8


# Selalu "ya" menghasilkan 50%; head product menjadi pembatal tepat bila kekuatannya satu.
def test_scoring_and_product():
    assert set(balanced(ITEMS, [True for _ in ITEMS], "composed", "matched")) == {1.0}
    assert set(balanced(ITEMS, [i["group"] == "composed" for i in ITEMS], "composed", "matched")) == {0.5}
    head = NegationHead(8, "product", 8)
    head.strength.data.fill_(50.0)
    features, mask = torch.randn(1, 3, 8), torch.ones(1, 3, dtype=torch.bool)
    out = []
    for count in range(3):
        head.detect.forward = lambda x, c=count: torch.where(torch.arange(3) < c, 50.0, -50.0)[None, :, None]
        out.append(head(features, mask)[0])
    assert torch.allclose(out[0], out[2], atol=1e-5) and torch.allclose(out[0], -out[1], atol=1e-5)


# Uji B gagal bila keunggulannya di bawah tiga poin, tanpa memengaruhi uji lain.
def test_decision():
    config = dict(CONFIG, bootstrap_draws=50)

    def arms(layer, control):
        return {"cancel": [[layer] * 40] * 3, "ordinary": [[control] * 40] * 3, "learned": [[control] * 40] * 3}

    tests = {"A_text": arms(0.9, 0.5), "A_talk": arms(0.9, 0.5), "B": arms(0.92, 0.9), "C_talk": arms(0.9, 0.5), "C_text": arms(0.9, 0.5)}
    seen = {"cancel": 0.97, "ordinary": 0.98, "learned": 0.98}
    report = judge({"small": tests, "large": tests}, {"small": seen, "large": seen}, config)
    assert report["passed"] == {"A": True, "A_talk": True, "B": False, "C": True}
    report = judge({"small": tests}, {"small": dict(seen, cancel=0.9)}, config)
    assert not report["guardrail"] and not report["passed"]["A"]
