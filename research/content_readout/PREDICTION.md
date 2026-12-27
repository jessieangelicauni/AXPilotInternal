# When do letters fail? Prediction for EXAONE-4.0-1.2B cut at 15 of 30 layers

Written 2026-12-27 (time: commit 308eeee), before any training loss or accuracy of an EXAONE run was seen.

Hypothesis: a cut model learns to answer by letter only if it keeps at least the layers up to the one where the content choice is formed.
Onset: first layer (every second one is read) where a content probe on the frozen model has covered 90% of the way from chance (37.5) to the best layer of that model. COPA and HellaSwag, 500 training and 300 validation questions.

| Model | Best probe | Onset | Letter runs that learned | Letter runs that failed |
|---|---|---|---|---|
| Qwen3.5-0.8B | 69.3 | 10 | 16, 20, 24 | |
| Qwen3.5-2B | 74.7 | 10 (just reached; 12 otherwise) | 12, 16, 20, 24 | |
| Qwen3-0.6B | 63.3 | 16 | 28 | 14 |
| Qwen3-1.7B | 83.3 | 16 | 21, 28 | 10, 14 |
| Qwen3.5-4B | 84.0 | 14 (read after commit 308eeee, before 3921cfb) | 16 | 8, 12 |
| EXAONE-4.0-1.2B | 56.3 | 10 | **predicted: 15 learns (above 55)** | |

The outcomes of the Qwen rows were known when the hypothesis was written. Only the EXAONE row is a real prediction.
