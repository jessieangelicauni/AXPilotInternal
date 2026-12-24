# Probability readout across depth (written before looking at any score, 2026-12-24 evening)
Published gap (EMNLP 2026, 2026.emnlp-main.958): final-layer confidence is badly calibrated outside English; the authors' fix "is post-hoc and requires a small per-language validation set", and "a per-instance scoring mechanism could further improve robustness".
Data: the same MMLU questions in English (cais/mmlu, MIT) and Korean (openai/MMMLU, MIT). Qwen3.5-2B, one forward pass, four option letters. Subjects are split in two halves: fit on ENGLISH questions of one half only, test on KOREAN questions of the other half, then swap. No Korean label is used by the layer.

Layer: start from zero and add each layer's change in the option scores, d_l. A change that only repeats the current preference is discounted: z_l = z_(l-1) + s_l * (1 - lam * max(0, cos(d_l, z_(l-1)))) * d_l, with s_l = exp(a + b*l/L + c*(l/L)^2). Four or fewer free numbers. Probability = softmax(z_L).

Rivals fitted the same way on English: final layer as is; temperature; best single layer plus temperature; the same layer without the discount (lam = 0); logistic head on hidden states with PCA.
Reference only, uses Korean labels: temperature fitted on Korean questions of the fitting half.

Step 1, is there a gap? If English temperature is within 0.01 NLL of the Korean-label reference on Korean, the published gap is not there for this model: drop.
Step 2, pass if the layer beats every rival in Korean NLL by at least 0.02 with the 95% interval beyond 0 (bootstrap over questions), and accuracy falls by at most 1 point.
