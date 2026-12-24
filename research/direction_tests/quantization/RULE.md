# Do low-bit weights hurt one-pass decisions more in Korean than in English? (written before the run)
Source limitation: EACL 2026 long.223 (quantization calibrated beyond English; ten languages, Korean not among them; decisions not studied).
No training. Qwen3.5-0.8B, public MMLU/MMMLU pairs already seen. Weights rounded to nearest, groups of 128, 4 and 3 bits (embedding and output layer untouched).
Measure per language: share of answers that change against the full-precision model, and the accuracy change.
Worth following only if, at 4 or 3 bits, Korean answers change at least 1.25 times as often as English ones with the 95% paired interval of the difference above 0,
AND Korean accuracy falls more than English accuracy (interval above 0). Otherwise dropped.

# Result: FAILED at 4 bits, dropped (n = 280)
Answers changed at 4 bits: English .604, Korean .543 (difference -.061, -.136 to .018). Accuracy lost: English .071, Korean .029.
The 3-bit run hit the time limit and was not finished. arXiv 2608.11786 already reports and repairs a 3-bit loss, Korean included.
