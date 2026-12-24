"""Dialogue construction, separation from earlier tests and the joint decision rule."""

import json
from pathlib import Path
import pytest
from korean_decision.cancellation import TEST_EVENTS
from korean_decision.double_negation import EVENTS
from korean_decision.short_answers import (ALL_HELD, ALL_SEEN, FORMS, FRESH_EVENTS, count_rule, judge_both, make_items,
                                           short_negation)

CONFIG = json.loads(Path("configs/short_answer_test.json").read_text(encoding="utf-8"))


# Letak 안 mengikuti jenis kata kerja.
def test_short_negation():
    assert short_negation("참석했다", False) == "참석 안 했"
    assert short_negation("갔다", False) == "안 갔"
    assert short_negation("권했다", False) == "안 권했"


# Label sama dengan paritas negasi relevan; training tidak memuat dua kata negasi.
def test_items():
    items = make_items("test", 1, 2)
    assert len(items) == 40 * len(FORMS)
    for item in items:
        assert all(item["text"][a:b] in ("않", "아니", "안") for a, b in item["spans"])
        assert item["label"] == (len(item["spans"]) + 1) % 2 and "[" not in item["text"]
    texts = {i["form"]: i["text"].split("글: ")[1] for i in make_items("train", 1, 2)[: len(FORMS)]}
    assert texts["neg_no"].endswith("회의에 참석 안 했어? B: 아니.")
    # Menghitung kata negasi benar pada pasangan yang membatalkan, tetapi salah bila satu negasi tidak relevan.
    held = {f: [count_rule(i) == bool(i["label"]) for i in items if i["form"] == f] for f in ALL_HELD}
    assert all(held["neg_no"]) and not any(held["tag_no"]) and not any(held["other_neg_no"])


# Kata kerja test belum pernah dipakai pada uji sebelumnya.
def test_fresh_verbs():
    old = {e[2] for e in EVENTS} | {e[1] for e in TEST_EVENTS}
    assert len(FRESH_EVENTS) == len(set(FRESH_EVENTS)) == 40 and not old & {e[1] for e in FRESH_EVENTS}
    assert all(e[1].endswith("다") and e[3].endswith("지") for e in FRESH_EVENTS)


# Gagal pada salah satu masalah menghentikan arah, walaupun masalah lain lulus.
@pytest.mark.parametrize("bad,expected", [(None, "continue"), ("tag_no", "stop")])
def test_joint_decision(bad, expected):
    config, forms = dict(CONFIG, bootstrap_draws=100), list(FORMS)

    # Head pembanding hanya menguasai bentuk yang sudah dilihat.
    def table(good):
        return [[[float(good(f)) for f in forms] for _ in range(40)]] * 2

    arms = {arm: table(lambda f: f in ALL_SEEN) for arm in ("ordinary", "learned")}
    arms["cancel"] = table(lambda f: f != bad and not (bad and f in ("neg_no", "other_neg_no")))
    report = judge_both({"small": arms, "large": arms}, dict.fromkeys(forms, 0.5), config)
    assert report["decision"] == expected
    assert report["families"]["double_negation"]["decision"] == "continue"
