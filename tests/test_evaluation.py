import math
import pytest
import torch
from korean_decision.evaluation import (
    metrics,
    fit_temperature,
    multiseed_cluster_bootstrap,
)


# Memastikan metrik benar untuk jumlah pilihan yang berbeda dan nilai confidence yang
# sama.
def test_known_ragged_metrics_and_ties():
    report = metrics([[0.0, 0.0], [0.0, 0.0, 0.0]], [0, 1])
    assert report["accuracy"] == 0.5
    assert report["nll"] == pytest.approx((math.log(2) + math.log(3)) / 2)
    assert report["brier"] == pytest.approx((0.5 + 2 / 3) / 2)
    tied = metrics([[0.0, 0.0]] * 4, [0, 0, 1, 1])
    assert tied["ece"] == 0.0
    assert metrics([[1000.0, -1000.0]], [1])["nll"] == 2000.0


# Memastikan fitting temperature memilih loss yang tidak lebih buruk dari kondisi awal
# dan ambang tetap saat evaluasi.
def test_calibration_does_not_increase_nll_and_threshold_is_frozen():
    logits, labels = [[9.0, 0.0], [9.0, 0.0], [0.0, 9.0], [0.0, 9.0]], [0, 1, 1, 0]
    temperature = fit_temperature(logits, labels)
    assert 0.05 <= temperature <= 20
    assert (
        metrics(logits, labels, temperature=temperature)["nll"]
        <= metrics(logits, labels)["nll"]
    )
    with pytest.raises(ValueError):
        metrics([[float("nan"), 0.0]], [0])
    with pytest.raises(ValueError):
        metrics(logits, labels, temperature=0)


# Memastikan perbandingan berpasangan dan beberapa seed cocok dengan kasus acuan yang
# diketahui.
def test_paired_cluster_and_multiseed_reference():
    rows = [
        dict(
            id=str(index),
            group_id=str(index // 2),
            target=index % 2,
            pair_id=str(index // 2),
            options=["a", "b"],
        )
        for index in range(8)
    ]
    good, bad = [row["target"] for row in rows], [1 - row["target"] for row in rows]
    result = multiseed_cluster_bootstrap(rows, [bad] * 3, [good] * 3, replicates=100)
    assert result["accuracy_difference_b_minus_a"] == 1.0
    assert result["ci95"] == [1.0, 1.0]
    with pytest.raises(ValueError, match="unaligned"):
        multiseed_cluster_bootstrap(rows, [bad[:-1]] * 3, [good] * 3, replicates=100)
    with pytest.raises(ValueError):
        multiseed_cluster_bootstrap(rows, [bad], [good], replicates=100)
