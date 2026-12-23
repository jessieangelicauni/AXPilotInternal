"""Quantify coverage changes on the fixed test sets and plot risk versus coverage."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path("runs/kornli_confidence_validation")
results = json.loads((ROOT / "results.json").read_text())
rng = np.random.default_rng(31415)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True, layout="constrained")
intervals = {}
colors = {"klue": "#16697a", "kornli": "#ab4a23"}
for ax, (model, tested) in zip(axes, results.items()):
    raw = json.loads((ROOT / f"{model}_predictions.json").read_text())
    t, threshold = tested["source_temperature"], tested["source_threshold"]
    bootstrap = {}
    for label, domain in [("KLUE-NLI", "klue"), ("KorNLI", "kornli")]:
        rows = raw[f"{domain}_test"]
        y = np.array([r["target"] for r in rows])
        conf, predicted = torch.tensor([r["logits"] for r in rows], dtype=torch.float64).div(t).softmax(-1).max(-1)
        conf, correct = conf.numpy(), predicted.numpy() == y
        accepted = conf >= threshold
        count = len(y)
        order = np.argsort(-conf, kind="stable")
        risk = 1 - np.cumsum(correct[order]) / np.arange(1, count + 1)
        ax.plot(100 * np.arange(1, count + 1) / count, risk * 100, linewidth=2, color=colors[domain], label=label)
        ax.scatter(100 * accepted.mean(), 100 * (1 - correct[accepted].mean()), s=47, color=colors[domain], zorder=3)
        indices = np.concatenate([
            rng.choice(np.flatnonzero(y == category), size=(5000, (y == category).sum()))
            for category in range(3)
        ], axis=1)
        sampled = accepted[indices]
        bootstrap[domain] = (sampled.mean(1), (correct[indices] & sampled).sum(1) / sampled.sum(1))
    def contrast(component):
        diff = 100 * (bootstrap["kornli"][component] - bootstrap["klue"][component])
        return [float(x) for x in np.quantile(diff, [0.025, 0.975])]
    intervals[model] = dict(domain_contrast="KorNLI minus KLUE-NLI, percentage points",
                            coverage_ci95=contrast(0), answered_accuracy_ci95=contrast(1),
                            note="Stratified bootstrap of unique-premise evaluation samples, with model, temperature and threshold held fixed.")
    ax.set_title({"qwen":"Qwen3-0.6B", "roberta":"KLUE-RoBERTa"}[model])
    ax.set_xlim(15, 100)
    ax.set_ylim(0, 65)
    ax.set_xlabel("Coverage (%)")
    ax.grid(alpha=0.23)
    ax.legend(frameon=False)
axes[0].set_ylabel("Error rate among answered examples (%)")
fig.suptitle("Confidence transfer in Korean natural language inference")
fig.supxlabel("Dots show the same KLUE-calibrated threshold applied to both datasets.", fontsize=9)
fig.savefig(ROOT / "risk_coverage.png", dpi=180)
(ROOT / "fixed_threshold_intervals.json").write_text(json.dumps(intervals, indent=2) + "\n", encoding="utf-8")
print(json.dumps(intervals, indent=2))
