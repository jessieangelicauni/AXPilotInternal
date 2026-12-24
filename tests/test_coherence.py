"""Projection, calibration and decision rules on synthetic answers with a known truth."""

import itertools
import json
from pathlib import Path
import pytest
import torch
from korean_decision.coherence import fit_calibration, judge, linked_questions, project

ROWS = {
    "ynat": dict(title="제목", label=6),
    "nli": dict(premise="글", hypothesis="문장", label=2),
    "boolq": dict(paragraph="글", question="질문?", label=1),
    "wic": dict(word="단수", context_1="가", context_2="나", label=True),
    "copa": dict(premise="글", question="결과", alternative_1="가", alternative_2="나", label=0),
}


# Relasi harus menunjuk opsi yang ada; jumlah pertanyaan tambahan harus sama antar-arm.
@pytest.mark.parametrize("task", ROWS)
def test_relations(task):
    _, original, paraphrases, linked = linked_questions(task, ROWS[task])
    assert len(paraphrases) == len(linked) > 0
    for _, options, relation in [original, *paraphrases, *linked]:
        assert len(relation) == len(original[1]) and set(relation) <= set(range(len(options)))
    if task in ("ynat", "nli"):
        assert [sum(r[y] for _, _, r in linked) for y in range(len(original[1]))] == [1] * len(original[1])
    else:
        assert linked[0][2] == [1, 0]


# Bentuk tertutup harus sama dengan mengondisikan joint independen pada jawaban yang konsisten.
def test_projection_matches_enumeration():
    torch.manual_seed(0)
    answers = [torch.randn(1, 3).double(), torch.randn(1, 2).double(), torch.randn(1, 2).double()]
    relations = [[0, 1, 2], [1, 0, 0], [0, 0, 1]]
    tables = [a.softmax(-1)[0] for a in answers]
    mass = {}
    for tuple_ in itertools.product(range(3), range(2), range(2)):
        for y in range(3):
            if tuple(r[y] for r in relations) == tuple_:
                mass[y] = float(tables[0][tuple_[0]] * tables[1][tuple_[1]] * tables[2][tuple_[2]])
    expected = torch.tensor([mass[y] for y in range(3)]).double()
    assert torch.allclose(project(answers, relations).softmax(-1)[0], expected / expected.sum())


# Kalibrasi harus memulihkan temperature dan bias yang diketahui.
def test_calibration_recovers_known_values():
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(20000, 3, generator=generator).double() * 2
    truth = logits * 0.5 + torch.tensor([0.6, 0.0, -0.6])
    labels = torch.multinomial(truth.softmax(-1), 1, generator=generator).squeeze(1)
    scale, shift = fit_calibration(logits, labels, 1e-6)
    assert float(scale) == pytest.approx(0.5, abs=0.03)
    assert float(shift[0] - shift[2]) == pytest.approx(1.2, abs=0.1)


# Aturan lulus hanya ketika pertanyaan terkait membawa informasi baru yang tidak dibawa parafrase.
@pytest.mark.parametrize("informative", [True, False])
def test_rules(informative):
    config = json.loads(Path("configs/coherence_test.json").read_text(encoding="utf-8"))
    config.update(tasks=["boolq"], items_per_task=600, bootstrap_draws=200)
    generator = torch.Generator().manual_seed(3)
    records = []
    for model in config["models"]:
        for n in range(600):
            label = n * 7 % 2
            sign = 2 * label - 1
            noise = lambda: float(torch.randn((), generator=generator))
            first = sign + 1.5 * noise()
            new = -sign + 1.5 * noise() if informative else noise()
            records.append(dict(model=model, task="boolq", label=label,
                                logits=dict(single=[[0.0, first]], paraphrase=[[0.0, first]], linked=[[0.0, new]]),
                                relations=dict(single=[[0, 1]], paraphrase=[[0, 1]], linked=[[1, 0]])))
    report = judge(records, config)
    assert report["passed"] is informative
