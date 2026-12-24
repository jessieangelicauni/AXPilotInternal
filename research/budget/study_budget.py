"""Study time budget. Set EFFECTIVE_TFLOPS from the one-hour speed check, then rerun.

GFLOP per token comes from count_training_cost.py (Transformers 5.27.1, base frozen, rank-16 LoRA).
"""
import sys

EFFECTIVE_TFLOPS = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
TRAIN_ITEMS = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
EPOCHS, TOKENS = 2, 128
TRAIN = {"0.8B": 2.14, "2B": 5.63, "0.6B": 1.87, "encoder": 0.66}  # encoder is an estimate
INFER = {"0.8B": 1.05, "2B": 2.81, "0.6B": 0.92, "encoder": 0.22}


def hours(tokens, gflop):
    return tokens * gflop / (EFFECTIVE_TFLOPS * 1000) / 3600


run = TRAIN_ITEMS * EPOCHS * TOKENS
primary = 5664 * TOKENS * 2  # clean and re-split
unseen = 1_000_000
rows = [
    ("tuning: 3 arms x 3 rates, quarter runs", 9 * hours(run / 4, TRAIN["0.8B"]), "train"),
    ("0.8B: 3 arms x 5 seeds + scrambled x 3", 18 * hours(run, TRAIN["0.8B"]), "train"),
    ("2B: 2 arms x 3 seeds", 6 * hours(run, TRAIN["2B"]), "train"),
    ("attention-only 0.6B x 3", 3 * hours(run, TRAIN["0.6B"]), "train"),
    ("Korean encoder x 3", 3 * hours(run, TRAIN["encoder"]), "train"),
    ("primary tests, all runs", 18 * hours(primary, INFER["0.8B"]) + 6 * hours(primary, INFER["2B"])
     + 3 * hours(primary, INFER["0.6B"]) + 3 * hours(primary, INFER["encoder"]), "other"),
    ("unseen families, 0.8B, 2 arms x 3 seeds", 6 * hours(unseen, INFER["0.8B"]), "other"),
    ("speed check, stop test, latency (allowance)", 3.0, "other"),
]
for name, h, _ in rows:
    print(f"{h:5.1f} h  {name}")
print(f"{sum(h for _, h, k in rows if k == 'train'):5.1f} h  training")
print(f"{sum(h for _, h, _ in rows):5.1f} h  whole study")
