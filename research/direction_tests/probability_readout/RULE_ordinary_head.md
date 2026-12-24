# Deciding test: is an ordinary head enough? (written before the run, 2026-12-24 21:05 Jakarta)
Data: public only. Up to 3,600 further English MMLU questions, none of them the 1,002 already used. Frozen Qwen3.5-2B, last hidden state.
Fit on English questions from one half of the subjects, test on the 1,002 Korean MMMLU questions from the other half, then swap (same halves as before).
Ordinary head: scaled hidden state, PCA, multinomial logistic regression. PCA size (40, 100, 200) and strength (4 values) are chosen by cross-validation on English only.
Reference: temperature fitted on Korean labels, and the same ordinary head trained on Korean labels; the better of the two in log loss counts.
STOP the idea if the English-trained head is within 0.03 log loss of the better reference, or if the 95% interval of the difference includes 0.
Continue only if it stays worse by more than 0.03 with the interval above 0. Then that remainder is the target.
