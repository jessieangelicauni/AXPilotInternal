# Wide and shallow decision models: cloud screen (written 2026-12-26 before any result)
Idea: a one-pass decision has no generation, so its latency on a small GPU is mostly set by the number of layers.
Cut a wider hybrid model (Qwen3.5-4B, 32 layers) early and train that, instead of using all 24 layers of the 0.8B.
Screen, no training of the models: state of the last token at every layer, one logistic probe per layer, public KoBEST
(copa, hellaswag, wic, boolq; 250 train items for the probe, 150 validation items for the score, same items for both models).
Layers are picked by 5-fold cross-validation on the probe's training items, never on the score items.
Go on only if the 4B cut at layer 16 or earlier beats the 0.8B (all layers allowed) by at least 5 points on the mean of the four tasks,
with the 95% paired interval above 0. Otherwise stop. A pass allows a laptop test only; latency must be measured there with fast kernels.

## Result, 2026-12-26 (600 score items, frozen models, linear probes; mean of copa, hellaswag, wic, boolq)
0.8B, best layers 51.3 | 4B cut 8: 40.7 | cut 12: 46.2 (-5.2, -10.0 to -0.2) | cut 16: 60.3 (+9.0, 4.2 to 13.8). Rule met, only at the deepest allowed cut.
WiC gives 52.0 for both: no gain on word sense. Layers beyond 16 of the 4B were not read. 4B at 16 layers does about 4 times the arithmetic of the 0.8B.

## Next rule, written before measuring
Latency on the laptop with the FAST kernels, random weights (no download, no training), batch 1, 100 tokens.
Go on to training only if the 4B at 16 layers has a median of at most 1.5 times the full 0.8B. Otherwise stop; the 2B is measured too, as a smaller option.

## Laptop latency, fast kernels, 2026-12-26 (median ms: 1 question of 100 tokens | 300 tokens | 16 questions)
0.8B/24 layers 37.3 | 39.1 | 127.9 (again at the end 37.9 | 37.8 | 121.1). 2B/12 19.4 | 33.4 | 128.2. 2B/16 25.2 | 44.3 | 169.5. 2B/24 38.5 | 64.5 | 251.5.
4B/12 27.2 | 61.9 | 236.1. 4B/16 34.9 | 82.5 | 312.3. Rule met (0.94 times the 0.8B at 1 question of 100 tokens), but 2.1 times at 300 tokens and 2.4 times in batches.
The full 2B is as fast as the 0.8B on one short question, so a trained full 2B is a required rival.

## Laptop training, seed 0, 2026-12-26 (configs/depth_cut.json): PASSED
small 71.4 | mid 79.0 | wide_cut 84.6. wide_cut minus small +13.2 (11.7 to 14.6); minus mid +5.6 (4.5 to 6.8). Ahead on all five tasks.

## Size-and-cut selector (rule in configs/size_and_cut.json, bd72c06; written before 2B states and the 7 trainings)
Cloud probe scores, written before any of the 7 trainings was reported (best layer up to cut / layer at cut):
0.8B 16: 49.8/51.7, 20: 49.8/50.8, 24: 51.3/48.8 | 2B 12: 44.5/48.0, 16: 57.7/59.2, 20: 58.0/58.7, 24: 57.7/56.0 | 4B 8: 40.7/42.3, 12: 46.2/46.2, 16: 60.3/60.3
Expected picks: 20 ms probe 2B/12, most weights 4B/8 (if it fits); 28 ms probe 2B/16, most weights 4B/12; 40 ms both 4B/16. So only 20 and 28 ms separate them.
Caution: probe differences under about 4 points are within noise (600 items).

### RESULT 2026-12-26 23:51 (1ce5875, seed 0, two epochs): all pass conditions met
ms (1x100) | four tasks | all five: 0.8B/16 24.5 75.2 68.8; 0.8B/20 29.6 75.7 69.5; 0.8B/24 36.3 78.1 71.4; 2B/12 19.7 78.4 72.1; 2B/16 25.7 84.6 77.8; 2B/20 31.0 85.5 78.8; 2B/24 38.1 86.0 79.0; 4B/8 16.0 42.8 39.7; 4B/12 24.9 52.7 47.8; 4B/16 33.6 91.3 84.6.
Spearman / mean loss at 20, 28, 40 ms: probe .83 / 0.0; probe at cut .83 / 0.0; parameters .58 / 22.5; latency .70 / 1.8.
Weak point (after the fact): without 4B/8 and 4B/12: parameters 1.00, probe .81. Those two barely learned (loss of last 100 steps .954 and .918, others .35 to .56), cause unknown.
Side finding: 2B/12 matches the full 0.8B (72.1 vs 71.4) at 19.7 vs 36.3 ms for one 100-token question; with 300 tokens 32.4 vs 38.3; with 16 questions 127 vs 124 (no gain).
One-epoch check: 0.8B/24 66.7, 2B/24 77.5, 4B/16 82.6.

### Collapse check, 2026-12-27 01:12 (eeb4e58, rule in configs/collapse_check.json): stage 1 passed, selector goes on
Four-task accuracy, first run / seed 1 / lr 3e-5 / lr 3e-4: 4B/8 42.8 41.8 42.8 43.4; 4B/12 52.7 42.8 51.9 43.2 (chance 43.8). Best minus the probe's pick: -35.0 (2B/12 78.4), -31.9 (2B/16 84.6).
Spearman with the best values: probe .85, parameters .58, latency .70. Why these cuts fail is unknown.
Rival still to beat, found after the results: "most weights among cuts that keep at least half of the layers" makes the same right picks at 20, 28 and 40 ms. The next test must contain cuts where the two rules disagree.

### Selector stopped, 2026-12-27 01:30, no further training
Over all budgets from 14 to 42 ms, "most weights, at least half of the layers" picks the best of the ten trained configurations every time. The probe is never better and loses 3.2 points near 24.5 to 25.6 ms (0.8B/16 instead of 2B/12). With probe scores for 15 more cuts it never chooses a cut below half depth where the simple rule has a choice, so new trainings could at best give a tie (compare.py; latencies of untrained cuts are interpolated).
The simple rule was found after the results and needs a test on another model family.
