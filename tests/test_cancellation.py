"""Data separation, exact cancellation and the decision rule of the second stop test."""

import json
from pathlib import Path
import pytest
import torch
from korean_decision.cancellation import HELD_OUT, NAMES, SEEN, TEST_EVENTS, NegationHead, build, make_items, train_head
from korean_decision.cancellation import judge
from korean_decision.double_negation import EVENTS

CONFIG = json.loads(Path("configs/cancellation_test.json").read_text(encoding="utf-8"))


# Label harus sama dengan paritas negasi yang ditandai, dan training memuat paling banyak satu kata negasi.
def test_labels_and_forms():
    event = ("회의에", "참석했다", "참석한", "참석하지")
    for form in {**SEEN, **HELD_OUT}:
        item = build(event, "민수", "지우", form)
        assert all(item["text"][a:b] in ("않", "아니") for a, b in item["spans"])
        assert item["label"] == (len(item["spans"]) + 1) % 2
        words = item["text"].count("않") + item["text"].count("아니")
        assert words <= 1 if form in SEEN else words >= 2
    assert build(event, "민수", "지우", "other_not_last")["text"].endswith("민수는 회의에 참석했지만 지우는 회의에 참석하지 않았다.")


# Kata kerja dan nama orang tidak boleh berpindah antar-split.
def test_splits_are_separate():
    assert len(TEST_EVENTS) == len(set(TEST_EVENTS)) == 40
    assert not {e[1] for e in TEST_EVENTS} & {e[2] for e in EVENTS}
    assert all(e[1].endswith("다") and e[3].endswith("지") for e in TEST_EVENTS)
    assert not set(NAMES["train"]) & set(NAMES["test"]) and not set(NAMES["validation"]) & set(NAMES["test"])
    assert all((ord(n[-1]) - 0xAC00) % 28 == 0 for names in NAMES.values() for n in names)
    assert len(make_items("test", 2, 1)) == 40 * 2 * 17


# Dua negasi pasti mengembalikan logit semula; token padding tidak berpengaruh.
def test_cancellation_is_exact():
    torch.manual_seed(0)
    head = NegationHead(8, "cancel", 8)
    features, mask = torch.randn(1, 4, 8), torch.tensor([[True, True, True, False]])
    logits = {}
    for count in range(3):
        # Detektor diganti agar tepat `count` token dianggap negasi.
        head.detect.forward = lambda x, c=count: torch.where(torch.arange(4) < c, 50.0, -50.0)[None, :, None]
        logits[count] = head(features, mask)[0]
    assert torch.allclose(logits[0], logits[2]) and torch.allclose(logits[0], -logits[1])


# Ukuran head harus sebanding agar hasil tidak berasal dari kapasitas.
def test_sizes_match():
    sizes = [sum(p.numel() for p in NegationHead(1024, k).parameters()) for k in ("ordinary", "learned", "cancel")]
    assert max(sizes) / min(sizes) < 1.02


# Training kecil harus menurunkan loss pada setiap jenis head.
@pytest.mark.parametrize("kind", ["ordinary", "learned", "cancel"])
def test_training_learns(kind):
    torch.manual_seed(0)
    features, targets = torch.randn(64, 5, 8), torch.zeros(64, 5)
    targets[::2, 1] = 1
    features[..., 0] = targets * 6
    data = [features, torch.ones(64, 5, dtype=torch.bool), targets, 1 - targets.sum(1)]
    config = dict(CONFIG, epochs=30, batch_size=16)
    head, loss = train_head(data, data, kind, 0.003, 0, config)
    assert loss < 0.4 and ((head(*data[:2])[0] > 0) == (data[3] > 0.5)).float().mean() > 0.9


# Layer hanya lanjut bila mengalahkan kedua pembanding pada kedua model.
@pytest.mark.parametrize("learned,expected", [(0.5, "continue"), (1.0, "stop")])
def test_decision(learned, expected):
    config = dict(CONFIG, bootstrap_draws=100)
    arms = {a: [[[v] * 17 for _ in range(40)]] * 2 for a, v in
            (("ordinary", 0.5), ("learned", learned), ("cancel", 1.0), ("ordinary_seen", 1.0))}
    assert judge({"small": arms, "large": arms}, config)["decision"] == expected
