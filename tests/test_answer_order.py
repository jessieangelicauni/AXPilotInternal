import copy
import pytest
from korean_decision.answer_order import check_answer_order


# Memastikan pemetaan jawaban tetap benar meskipun posisi dan jumlah pilihan berbeda.
def test_answer_mapping_and_inputs_unchanged():
    rows = [
        dict(id="one", options=["bad", "correct", "wrong"], target=1),
        dict(id="two", options=["correct", "bad"], target=0),
    ]
    before = copy.deepcopy(rows)

    # Meniru model yang memilih isi jawaban, bukan posisi tetap.
    def by_content(items):
        return [dict(prediction=item["options"].index("correct")) for item in items]

    report = check_answer_order(rows, by_content, by_content(rows))
    for value in report["results"].values():
        assert value["accuracy"] == 1
        assert value["agreement_with_original"] == 1
    assert rows == before


# Memastikan model yang selalu memilih posisi pertama terdeteksi tidak stabil.
def test_position_bias_detected():
    rows = [dict(id="one", options=["a", "b", "c"], target=0)]

    # Meniru model yang selalu memilih huruf A.
    def first(items):
        return [dict(prediction=0) for _ in items]

    report = check_answer_order(rows, first, first(rows))
    assert report["results"]["rotate"]["agreement_with_original"] == 0
    assert report["results"]["reverse"]["accuracy"] == 0
    with pytest.raises(ValueError):
        check_answer_order([], first, [])
