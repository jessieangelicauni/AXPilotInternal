"""Core categorical metrics, calibration, and paired multi-seed intervals."""

from collections import defaultdict
import math
import torch


# Mengubah skor tiap contoh menjadi probabilitas dengan temperature, setelah memeriksa
# skor dan targetnya.
def distributions(logits, targets, temperature=1.0):
    if (
        not math.isfinite(temperature)
        or temperature <= 0
        or len(logits) != len(targets)
        or not logits
    ):
        raise ValueError(
            "nonempty aligned logits/targets and positive finite temperature required"
        )
    result = []
    for scores, target in zip(logits, targets):
        scores = torch.as_tensor(scores, dtype=torch.float64).detach().cpu()
        if scores.ndim != 1 or len(scores) < 2 or not torch.isfinite(scores).all():
            raise ValueError("each logit row must have >=2 finite scores")
        if type(target) is not int or not 0 <= target < len(scores):
            raise ValueError("invalid target")
        result.append(torch.softmax(scores / temperature, -1))
    return result


# Mengukur akurasi serta kualitas probabilitas dengan NLL, Brier, dan ECE.
def metrics(logits, targets, *, temperature=1.0, bins=10):
    if type(bins) is not int or bins < 1:
        raise ValueError("bins must be a positive integer")
    probabilities = distributions(logits, targets, temperature)
    correct = torch.tensor(
        [int(row.argmax()) == target for row, target in zip(probabilities, targets)],
        dtype=torch.float64,
    )
    confidences = torch.tensor(
        [float(row.max()) for row in probabilities], dtype=torch.float64
    )
    brier_scores = []
    for row, target in zip(probabilities, targets):
        truth = torch.nn.functional.one_hot(torch.tensor(target), len(row))
        brier_scores.append(float((row - truth).square().sum()))
    reliability = []
    calibration_error = 0.0
    for index in range(bins):
        low = index / bins
        high = (index + 1) / bins
        if index == bins - 1:
            selected = (confidences >= low) & (confidences <= high)
        else:
            selected = (confidences >= low) & (confidences < high)
        count = int(selected.sum())
        accuracy = float(correct[selected].mean()) if count else None
        confidence = float(confidences[selected].mean()) if count else None
        if count:
            calibration_error += count / len(targets) * abs(accuracy - confidence)
        reliability.append(
            dict(
                lower=low,
                upper=high,
                count=count,
                accuracy=accuracy,
                confidence=confidence,
            )
        )
    return dict(
        count=len(targets),
        accuracy=float(correct.mean()),
        nll=metrics_nll(logits, targets, temperature),
        brier=sum(brier_scores) / len(targets),
        ece=calibration_error,
        bins=bins,
        reliability=reliability,
    )


# Mencari temperature dengan loss kalibrasi terkecil menggunakan data calibration saja,
# bukan data test.
def fit_temperature(logits, targets):
    """Deterministic bounded scalar search on CALIBRATION ONLY, in [0.05,20]."""
    distributions(logits, targets)
    matrix = torch.full(
        (len(logits), max(map(len, logits))), -torch.inf, dtype=torch.float64
    )
    for index, row in enumerate(logits):
        matrix[index, : len(row)] = torch.as_tensor(row, dtype=torch.float64)
    labels = torch.tensor(targets)

    # Menghitung cross-entropy pada satu calon temperature agar pencarian dapat
    # membandingkan kualitas kalibrasinya.
    def calibration_loss(log_temperature):
        temperature = math.exp(log_temperature)
        scaled_scores = matrix / temperature
        loss = torch.nn.functional.cross_entropy(scaled_scores, labels)
        return float(loss)

    left, right = math.log(0.05), math.log(20.0)
    ratio = (math.sqrt(5) - 1) / 2
    for _ in range(70):
        left_probe, right_probe = right - ratio * (right - left), left + ratio * (
            right - left
        )
        if calibration_loss(left_probe) < calibration_loss(right_probe):
            right = right_probe
        else:
            left = left_probe
    candidates = [1.0, 0.05, 20.0, math.exp((left + right) / 2)]
    best_temperature = candidates[0]
    best_loss = calibration_loss(math.log(best_temperature))
    for temperature in candidates[1:]:
        loss = calibration_loss(math.log(temperature))
        if loss < best_loss:
            best_temperature = temperature
            best_loss = loss
    return best_temperature


# Menghitung rata-rata negative log-likelihood secara stabil untuk menilai probabilitas
# jawaban yang benar.
def metrics_nll(logits, targets, temperature):
    # Log-softmax stays accurate even when an answer has a tiny probability.
    losses = []
    for scores, target in zip(logits, targets):
        scores = torch.as_tensor(scores, dtype=torch.float64)
        log_probabilities = torch.log_softmax(scores / temperature, -1)
        losses.append(-float(log_probabilities[target]))
    return sum(losses) / len(targets)


# Mengestimasi selisih dua metode dengan mengambil ulang seed dan grup agar variasi
# keduanya ikut dihitung.
def multiseed_cluster_bootstrap(
    rows, predictions_a, predictions_b, *, seed=42, replicates=2000
):
    if (
        len(predictions_a) != len(predictions_b)
        or len(predictions_a) < 2
        or not rows
        or replicates < 100
    ):
        raise ValueError(">=2 matched seeds and >=100 replicates required")
    if any(
        len(seed_predictions) != len(rows)
        for seed_predictions in [*predictions_a, *predictions_b]
    ):
        raise ValueError("unaligned predictions")
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["group_id"]].append(index)
    if len(groups) < 2:
        raise ValueError("at least two independent clusters required")
    differences = torch.tensor(
        [
            [
                float(seed_predictions_b[index] == row["target"])
                - float(seed_predictions_a[index] == row["target"])
                for index, row in enumerate(rows)
            ]
            for seed_predictions_a, seed_predictions_b in zip(
                predictions_a, predictions_b
            )
        ],
        dtype=torch.float64,
    )
    sizes = torch.tensor(
        [len(indices) for indices in groups.values()], dtype=torch.float64
    )
    sums = torch.stack(
        [differences[:, indices].sum(-1) for indices in groups.values()], dim=1
    )
    generator = torch.Generator().manual_seed(seed)
    effects = []
    for _ in range(replicates):
        sampled_seeds = torch.randint(
            len(predictions_a), (len(predictions_a),), generator=generator
        )
        sampled_groups = torch.randint(len(groups), (len(groups),), generator=generator)
        effects.append(
            sums[sampled_seeds][:, sampled_groups].sum()
            / (len(sampled_seeds) * sizes[sampled_groups].sum())
        )
    return dict(
        effect_b_minus_a=float(differences.mean()),
        endpoint="accuracy",
        accuracy_difference_b_minus_a=float(differences.mean()),
        per_seed_differences=differences.mean(-1).tolist(),
        ci95=torch.quantile(
            torch.stack(effects), torch.tensor([0.025, 0.975], dtype=torch.float64)
        ).tolist(),
        seeds=len(predictions_a),
        clusters=len(groups),
        replicates=replicates,
        seed=seed,
        method="paired resampling of seed indices and group_id clusters; percentile CI",
        limitation="No p-value/multiplicity claim; cluster independence and adequate seed/sample counts are required.",
    )
