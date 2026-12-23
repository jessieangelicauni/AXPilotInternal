import copy
import pytest
from korean_decision.pilot import choose_groups


# Membuat data kecil yang beberapa contohnya memang berasal dari kelompok yang sama.
def sample_rows():
    return [
        dict(
            id=f"{group}:{item}",
            group_id=str(group),
            source="unit",
            split="train",
            state=f"group {group} item {item}",
            question="choose",
            options=["a", "b"],
            target=group % 2,
        )
        for group in range(12)
        for item in range(2)
    ]


# Memastikan pilihan dapat diulang, menjaga seluruh anggota grup, dan tidak mengubah sumber.
def test_group_sampling():
    rows = sample_rows()
    before = copy.deepcopy(rows)
    selected = choose_groups(rows, 8, 42)
    assert selected == choose_groups(rows, 8, 42)
    assert len(selected) == 8
    assert sum(row["target"] == 0 for row in selected) == 4
    assert sum(row["target"] == 1 for row in selected) == 4
    ids = {row["id"] for row in selected}
    groups = {row["group_id"] for row in selected}
    assert all(row["id"] in ids for row in rows if row["group_id"] in groups)
    assert rows == before


# Memastikan target kecil tidak membelah grup dan permintaan besar mengembalikan semua data.
def test_group_budget_is_soft():
    rows = sample_rows()
    assert len(choose_groups(rows, 3, 42)) == 4
    assert len(choose_groups(rows, 100, 42)) == len(rows)
    with pytest.raises(ValueError):
        choose_groups(rows, 1, 42)


# Memastikan perbandingan memakai ID, bukan urutan baris, dan menolak target yang berbeda.
def test_paired_prediction_counts():
    from scripts.summarize_pilot import paired_counts

    first = [
        dict(id=str(i), target=i % 2, prediction=(i % 2 if i < 2 else 1 - i % 2))
        for i in range(4)
    ]
    second = [
        dict(id=str(i), target=i % 2, prediction=(i % 2 if i in [0, 2] else 1 - i % 2))
        for i in range(4)
    ]
    result = paired_counts(first, list(reversed(second)))
    assert result == dict(
        both_correct=1, first_only_correct=1, second_only_correct=1, both_wrong=1
    )
    second[0]["target"] = 1
    with pytest.raises(ValueError, match="targets"):
        paired_counts(first, second)
