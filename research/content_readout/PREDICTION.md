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

## A rival predictor, written before the new cuts were trained

Preprint 2605.07271 ties the collapse of pruned models to the layer where the letter decision appears. The same 90% line on a letter probe (last prompt token, same questions) gives: 0.8B 20, 2B 16, 4B 20 or later (only 20 of 32 layers read), 0.6B 28, 1.7B 22.
Its slack is -4 or more for every known run that learned and -8 or less for every one that failed, so with a freely chosen threshold it also separates the 16 known runs. The known runs therefore do not show that content is the right quantity.

The new cuts of `configs/onset_cuts.json` do:

| Cut | Content onset says | Letter onset says (threshold between -8 and -4) |
|---|---|---|
| 0.8B/8 | fails | fails (-12) |
| 0.8B/10 | learns | fails (-10) |
| 2B/8 | fails | fails (-8) |
| 2B/10 | learns | open (-6) |
| 4B/14 | learns | open (-6 or less) |
| 0.6B/16 | learns | fails (-12) |
| 1.7B/16 | learns | open (-6) |
| 1.7B/18 | learns | learns (-4) |

0.8B/10 and 0.6B/16 separate the two explanations.

## Result (seed 0, commit 3921cfb): the content onset FAILED its test

| Cut | Accuracy | Content onset said | |
|---|---|---|---|
| 0.8B/8 | 39.7 | fails | right |
| 0.8B/10 | 40.3 | learns | wrong |
| 2B/8 | 40.4 | fails | right |
| 2B/10 | 49.0 | learns | wrong |
| 4B/14 | 75.9 | learns | right |
| 0.6B/16 | 50.5 | learns | wrong |
| 1.7B/16 | 55.9 | learns | right, by 0.9 points |
| 1.7B/18 | 69.1 | learns | right |

5 of 8 (needed 7), 1 of 3 against the half rule (needed 2). No predictive claim is made for the content onset.
"Keep at least half of the layers" gets 6 of these 8.
The letter onset, written down as the rival before these runs, is right on all five cuts where it took a side and leaves three open. It is close to preprint 2605.07271, so it is not a claim of this project either.

The EXAONE prediction above was also wrong: cut at 15 and read by letter it reached 40.5 on the closed test set (three seeds), not above 55.
