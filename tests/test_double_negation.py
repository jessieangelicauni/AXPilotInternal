"""Sentence construction and the decision rule for the double-negation test."""

import json
from pathlib import Path
import pytest
from korean_decision.double_negation import EVENTS, FORMS, judge, questions, sentence

CONFIG = json.loads(Path("configs/double_negation_test.json").read_text(encoding="utf-8"))


# Subjek harus berakhir vokal agar partikel 는 dan 가 benar; akar harus berakhir 지.
def test_events_are_well_formed():
    assert len(EVENTS) == len(set(EVENTS)) == 48
    for subject, thing, past, _, stem in EVENTS:
        assert (ord(subject[-1]) - 0xAC00) % 28 == 0, subject
        assert past.endswith("다") and stem.endswith("지") and thing


# Jawaban benar mengikuti paritas negasi dan ikut berpindah ketika pilihan dibalik.
def test_gold_answers():
    event = EVENTS[0]
    assert sentence(event, "double_cleft") == "민수가 회의에 참석하지 않은 것은 아니다."
    for form, (_, count, _) in FORMS.items():
        items = questions(event, form)
        chosen = {item[3][item[4]] for item in items if item[0] == "statement"}
        assert chosen == {sentence(event, "single" if count % 2 else "plain")}
        assert {item[3][item[4]] for item in items if item[0] == "yes_no"} == {"아니요" if count % 2 else "예"}


# Model tiruan menguji ketiga keputusan: masalah ada, tidak ada, dan model terlalu lemah.
@pytest.mark.parametrize("wrong,expected", [
    (("double",), "continue"), ((), "stop"), (("matched", "double"), "inconclusive"),
])
def test_decision(wrong, expected):
    config, rows = dict(CONFIG, bootstrap_draws=100), []
    for model in config["models"]:
        for number, event in enumerate(EVENTS):
            for form, (_, _, role) in FORMS.items():
                for name, _, _, _, gold in questions(event, form):
                    # Bias huruf A sebesar 3 harus hilang setelah kedua urutan dirata-ratakan.
                    logits = [3.0, 0.0]
                    logits[1 - gold if role in wrong else gold] += 1
                    rows.append(dict(model=model, event=number, form=form, format=name, gold=gold, logits=logits))
    assert judge(rows, config)["decision"] == expected
