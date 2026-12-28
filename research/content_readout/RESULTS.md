# Reading options by content in models cut short

Question: a language model cut to half of its layers or fewer often cannot learn to answer a multiple-choice question by letter.
Does it still work if each option is scored at its own last token, in the same single pass?

All numbers here: seed 0, 3,310 public Korean questions (KMMLU, KoBEST), mean accuracy of five tasks, two option orders.
Time: one question of 100 tokens on an RTX 5050 laptop. The content readout itself was not timed separately yet.
Every rule was committed before its runs. These are exploratory results. The confirmation study is `configs/confirm_content.json`.

| Model / layers kept | ms | Letter | Content | Rule |
|---|---|---|---|---|
| Qwen3.5-4B / 8 of 32 | 16.0 | 39.7 | 57.4 | `configs/content_readout.json` |
| Qwen3.5-4B / 12 of 32 | 24.9 | 47.8 | 76.3 | |
| Qwen3.5-2B / 12 of 24 | 19.7 | 72.1 | 75.0 | |
| Qwen3.5-0.8B / 24 of 24 | 36.3 | 71.4 | 65.7 | |
| Qwen3-1.7B / 14 of 28 | 16.1 | 40.3 | 67.1 | `configs/content_readout_qwen3.json` |
| Qwen3-0.6B / 28 of 28 | 30.0 | 62.9 | 62.2 | |

Other Qwen3 letter runs: 0.6B/14 39.5, 1.7B/10 40.1, 1.7B/21 72.0 (24.7 ms), 1.7B/28 74.8 (33.2 ms).

## Controls (`configs/letter_controls.json`): passed
| Control, still read at the last prompt token | Accuracy | Content minus control |
|---|---|---|
| Qwen3-1.7B/14, trained output rows | 40.0 | +27.1 (25.5 to 28.7) |
| Qwen3-1.7B/14, six epochs instead of two | 52.9 | +14.2 (12.6 to 15.8) |
| Qwen3.5-4B/12, trained output rows | 40.0 | +36.3 (34.9 to 37.6) |

Three other settings of Qwen3.5-4B/12 with letters (another seed, a third and three times the learning rate) also failed: `configs/collapse_check.json`.

## What the results do not show
- Letters are not impossible for a cut model: with three times the training 1.7B/14 rises from 40.3 to 52.9 and its loss is still falling. "Learns far more slowly" is supported, "cannot" is not. Longer runs are untested.
- With more time per question a letter model is better: Qwen3.5-2B/16 77.8 at 25.7 ms, Qwen3-1.7B/21 72.0 at 24.7 ms.
- Content is not better in general. It costs the full Qwen3.5-0.8B 5.7 points.
- At equal readout the larger cut model is hardly better: 4B/12 minus 2B/12, both by content, +1.3 (-0.0 to 2.6).
- Options without the question already give 50.3 on COPA and HellaSwag (frozen 4B/12, chance 37.5), against 74.7 with it.

## Stopped on the way
- Choosing model size and cut with a probe (`research/size_and_cut/RESULTS.md`).
- "Most weights, at least half of the layers" as a general rule (`configs/half_depth.json`): it fails in Qwen3, where 0.6B/14 and 1.7B/14 stay at chance with letters. The two 4B letter runs were not made.

## Letters and contents trained together (`configs/joint_readout.json`): FAILED, 0 of 4 models gain
| Model | Letter alone | Content alone | Joint letter | Joint content | Joint sum | Sum of two separate models |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B/24 | 71.4 | 65.7 | 71.0 | 70.4 | 70.9 | 71.5 |
| Qwen3.5-2B/16 | 77.8 | not run | 78.0 | 77.5 | 77.8 | |
| Qwen3-0.6B/28 | 62.9 | 62.2 | 63.2 | 62.2 | 63.1 | 64.1 |
| Qwen3-1.7B/14 | 40.3 | 67.1 | 42.5 | 63.7 | 63.1 | 66.7 |

Useful as a fourth control: in 1.7B/14 the content is learned (63.7) and supervised directly, and the letters still are not (42.5).
So knowing the right option is not what the letters lack there. This fits the two-stage account (Findings of ACL 2026.1144) but does not prove that layers are missing.

## Time of the whole decision (`configs/confirm_content.json`, one question of 100 tokens, median ms, letter / content)
Qwen3.5-2B/12 22.0 / 22.0, 0.8B/24 37.1 / 37.2, 4B/12 29.6 / 29.7, Qwen3-1.7B/14 17.1 / 17.4, 0.6B/28 26.3 / 27.0, EXAONE-1.2B/15 16.5 / 16.7, HyperCLOVA X-0.5B/24 17.5 / 17.9.
The content readout costs at most 0.7 ms. The speed claim FAILED: the cut model takes .59, .66 and .95 of the time of the full smaller one, and 0.65 was needed in two pairs.
With 300 tokens or 16 questions at once the gain is small or gone.

## EXAONE and its start token (27 December, exploratory)

All prompts of this project were built without special tokens. Qwen has no start token; EXAONE-4.0-1.2B has one (`[BOS]`), and leaving it out hurts it.
Whole untrained model, 40 COPA items: log probability per character of the true ending -3.00 without it, -2.29 with it.
Frozen model, first 16 layers, content probe on COPA and HellaSwag (600 training, 400 validation questions, chance 37.5):

| Layer | Without | With |
|---|---|---|
| 10 | 54.5 | 55.8 |
| 12 | 55.0 | 61.5 |
| 14 | 56.0 | 62.8 |
| 16 | 54.0 | 65.8 |

Whether this also explains the weak training is tested by `configs/exaone_check.json`. The planned EXAONE runs of `configs/confirm_content.json` are not changed and are reported as they come out.

## Confirmation study (`configs/confirm_content.json`): 33 of 33 runs, opened once on 28 December 2026, 00:37 WIB

Closed test set of 6,164 questions, seeds 1 to 3. Chance about 40. Raw files: branch `claude/laptop-results`, commit 0905aa3. The report was recomputed from them.

| Model / layers kept | ms | Letter | Content | Change | Seeds |
|---|---|---|---|---|---|
| Qwen3.5-4B / 12 of 32 | 29.7 | 44.9 | 76.0 | +31.1 (30.2 to 32.0) | +36.1, +21.3, +36.0 |
| Qwen3-1.7B / 14 of 28 | 17.4 | 40.5 | 63.8 | +23.2 (22.2 to 24.3) | +24.7, +23.7, +21.2 |
| EXAONE-1.2B / 15 of 30 | 16.6 | 40.5 | 50.6 | +10.0 (9.2 to 10.8) | +6.9, +0.5, +22.8 |
| Qwen3.5-2B / 12 of 24 | 22.0 | 70.6 | 73.3 | +2.8 (2.1 to 3.4) | +3.3, +1.8, +3.1 |

Whole models by letter: Qwen3.5-0.8B 69.0, Qwen3-0.6B 61.3, HyperCLOVA X 0.5B 70.2.

- Claim 1 (repair) holds in both Qwen families.
- EXAONE meets the rule as coded (mean at least 3, interval above 0, every seed above 0). It fails a stricter reading that asks 3 points of every seed: seed 2 stays at chance (41.0). No claim beyond Qwen is made from it.
- The prediction that EXAONE cut at 15 learns letters (above 55) was wrong: 40.5.
- Claim 2 (speed) fails: one of three pairs, two were needed. Qwen3.5-2B/12 by content beats whole 0.8B by 4.3 points at 0.59 of its time.
- With 12 layers each and content, 4B leads 2B by 2.7 points (1.9 to 3.4).
- Six runs of seed 1 were made with PyTorch's share of the GPU memory capped at 0.8, the others at 0.7. No training setting differs.

## EXAONE check (`configs/exaone_check.json`): 6 runs, 28 December 2026, 01:37 WIB. Exploratory, seed 1, 3,310 validation questions

| EXAONE-4.0-1.2B | Letter | Content |
|---|---|---|
| Cut at 15, no start token | 40.4 | 53.6 |
| Cut at 15, with its start token | 52.2 | 66.8 |
| Whole (30), no start token | 68.5 | 65.4 |

- The missing start token is a cause: +13.2 points for content (11.5 to 14.8).
- The cut is a cause: whole letter minus cut content +14.9 (13.1 to 16.6), both without the token.
- The model and the settings are not: the whole model learns.
- WiC stays at chance in every arm (43.4 to 52.8).
- The whole model was not trained with the token, so 66.8 against 68.5 is not a clean comparison.
- Same seed and settings as the confirmation run, yet the last training loss differs (0.682 against 0.865): training without the token is unstable even within one seed.
- Next, by the rule: three seeds with the token on the closed test (`--part exaone` of `scripts/run_extra_study.py`), shown beside the planned runs.

## Korean-made cut model (`configs/extra_study.json`, part korean): 6 runs, 28 December 2026, 02:04 WIB. Closed test, seeds 1 to 3

| HyperCLOVA X 0.5B / 12 of 24, with its start token | Mean | Seeds | kmmlu, boolq, copa, hellaswag, wic |
|---|---|---|---|
| Letter | 40.5 | 40.9, 40.9, 39.8 | 24.0, 50.1, 51.2, 28.1, 49.1 |
| Content | 64.6 | 61.6, 67.0, 65.3 | 30.1, 66.8, 82.6, 80.5, 63.0 |

- Content minus letter +24.1 (23.1 to 25.1), seeds +20.7, +26.1, +25.5: holds, also under the stricter reading. By the written rule the claim may go beyond Qwen.
- The arm was chosen after the training losses of EXAONE were seen, before any test accuracy.
- The whole model (70.2 by letter) was run without the start token, so the two are not a clean pair.

## Run log, part rivals, 28 December 2026

04:09 WIB: text scoring of Qwen3.5-4B / 12 (seed 2, step 300 to 350) ran out of GPU memory at our own limit of 0.7 of the card (5.57 GiB). No report was opened. Decision, before any test accuracy of this part was seen: finish Qwen3-1.7B / 14 first, then run the two missing 4B seeds with the limit at 0.8, which six confirmation runs also used. The limit does not enter the computation. If memory runs out again, the 4B text arm is reported with seed 1 only and named as such.

## Whole or cut (`configs/depth_contrast.json`): 12 runs, 28 December 2026, 07:20 WIB. Closed test, seeds 1 to 3

| Whole model | Letter | Content | Change | Seeds |
|---|---|---|---|---|
| Qwen3-1.7B / 28 | 72.2 | 70.4 | -1.8 (-2.3 to -1.2) | -1.0, -3.4, -0.9 |
| Qwen3-0.6B / 28 | 61.3 | 59.2 | -2.1 (-2.8 to -1.4) | -3.2, -1.3, -1.7 |
| Qwen3.5-0.8B / 24 | 69.0 | 67.9 | -1.1 (-1.7 to -0.5) | -1.5, -1.4, -0.4 |

Gain from content on the cut model minus the same gain on the whole model (needed: 10 points, interval above 0, in every seed):

- Qwen3-1.7B, 14 against 28 layers: +25.0 (23.8 to 26.1), seeds +25.7, +27.2, +22.1
- Qwen3-1.7B / 14 against whole Qwen3-0.6B: +25.3 (24.1 to 26.5), seeds +27.9, +25.1, +22.9
- Qwen3.5-4B / 12 against whole Qwen3.5-0.8B: +32.2 (31.2 to 33.3), seeds +37.6, +22.7, +36.3

**Passes.** Only the first contrast compares a model with itself; the other two also change the size.

## EXAONE with its start token (`configs/extra_study.json`, part exaone): 6 runs, 28 December 2026, 08:10 WIB. Closed test, seeds 1 to 3

| EXAONE-1.2B / 15 of 30, with its start token | Mean | Seeds | kmmlu, boolq, copa, hellaswag, wic |
|---|---|---|---|
| Letter | 48.4 | 51.5, 46.4, 47.3 | 26.3, 57.9, 70.8, 37.6, 49.4 |
| Content | 63.4 | 62.0, 65.7, 62.5 | 33.0, 76.7, 78.6, 77.9, 50.8 |

- Content minus letter +15.0 (14.1 to 16.0), seeds +10.5, +19.4, +15.2: holds.
- Added after the planned EXAONE runs and the check were known. It supports the claim for Korean-made models, which rests on HyperCLOVA X.
- WiC stays at chance.

## Other readouts (`configs/extra_study.json`, part rivals): finished 28 December 2026, 10:05 WIB. Closed test, seeds 1 to 3 (frozen head: one run)

| Readout | Qwen3-1.7B / 14 | ms | Qwen3.5-4B / 12 | ms |
|---|---|---|---|---|
| Letter | 40.5 | | 44.9 | |
| Frozen head | 55.9 | | 60.2 | |
| Full-text scoring | 61.2 (60.5, 61.5, 61.6) | 38.1 | 71.2 (70.7, 71.1, 71.6) | 80.7 |
| Content | 63.8 (64.8, 64.6, 61.9) | 19.5 | 76.0 (76.4, 75.3, 76.4) | 28.1 |

- Content minus frozen: +7.8 (6.8 to 8.9) and +15.8 (14.7 to 16.9). Training the cut model is worth it.
- Content minus text: +2.6 (1.6 to 3.6), seeds +4.3, +3.1, +0.3, and +4.8 (4.1 to 5.6), seeds +5.6, +4.2, +4.7. Content is competitive.
- Text scoring also repairs most of the gap (+20.7 and +26.3 over letters), so the claim is that letters fail, not that only content works.
- Text reads left to right only in Qwen3.5, and keeps no question cache. Its 4B runs of seeds 2 and 3 used the 0.8 memory limit.

## Which layers are removed (`configs/which_layers.json`): 12 runs, 28 December 2026, 12:12 WIB. Closed test, seeds 1 to 3

| Qwen3-1.7B, 14 of 28 layers | Letter | Content | Change | Seeds |
|---|---|---|---|---|
| First 14 (known before) | 40.5 | 63.8 | +23.2 (22.2 to 24.3) | +24.7, +23.7, +21.2 |
| First 13 and the last | 39.5 | 56.9 | +17.4 (16.5 to 18.3) | +18.4, +15.9, +17.9 |
| 14 with the highest Block Influence | 39.5 | 43.7 | +4.2 (3.3 to 5.2) | +3.0, +1.4, +8.3 |

- Letters fail in all three. Losing the last layer alone does not explain it.
- By the rule as written and coded, the repair holds for both new choices, which would allow a claim for any choice of layers. The paper does not use it: with the influence choice the accuracy stays close to guessing, and one seed gains only 1.4 points. The claim is limited to models that keep their first layers in order.
- Content with the last layer kept is 6.8 points below the first 14 (6.1 to 7.6); with the influence choice 20.0 points below (18.8 to 21.2).
- Looked at afterwards, not in the rule: training loss, first to last tenth of the steps, fell from about 0.92 to 0.56 for the first 14, to about 0.72 with the last layer, and stayed at 0.90 to 0.95 for the influence choice.
- One model and one depth. The influence choice is a single measurement on 256 training questions, not a full copy of ShortGPT.

## Kanana (`configs/extra_study.json`, part kanana): 6 runs, 28 December 2026, 13:36 WIB. Closed test, seeds 1 to 3

| Kanana 1.5 2.1B / 16 of 32, with its start token | Mean | Seeds | kmmlu, boolq, copa, hellaswag, wic |
|---|---|---|---|
| Letter | 40.6 | 41.1, 40.3, 40.4 | 25.2, 50.2, 51.7, 26.5, 49.3 |
| Content | 75.5 | 75.8, 75.1, 75.5 | 35.6, 81.3, 92.4, 86.0, 81.9 |

- Content minus letter +34.9 (34.0 to 35.8), seeds +34.7, +34.8, +35.1: holds, also under the stricter reading.
- The whole Kanana was not trained, so the cost of the cut is unknown.

## Inside the letter models (`configs/why_letters.json`): Qwen3-1.7B, seeds 2 and 3, 28 December 2026, 14:50 WIB. Validation questions, no training of the language model

| State read by a small classifier | End of each option | Last token |
|---|---|---|
| Cut to 14, layer 14 (letter 40.9) | 55.7 | 47.7 |
| Whole, layer 6 (letter 74.5) | 43.7 | 41.0 |
| Whole, layer 10 | 48.4 | 41.0 |
| Whole, layer 14 | 61.9 | 50.8 |
| Whole, layer 18 | 71.6 | 70.9 |
| Whole, layer 22 | 71.5 | 74.4 |
| Whole, layer 26 | 71.5 | 74.5 |
| Whole, layer 28 | 71.3 | 74.5 |

- 1 knows: holds. Option classifier minus letters +14.8 (13.4 to 16.2), seeds +14.1, +15.4.
- 2 does not arrive: **fails**. Option minus last token +8.0 (6.7 to 9.3), seeds +7.3, +8.6; at least 10 was needed.
- 3 arrives later: holds, narrowly. At layer 14 +11.1 (9.8 to 12.2), seeds +12.1, +10.0 against a limit of 10; at layer 28 the last token equals the letters.
- 4 upper layers carry it: holds. Blocking layers 15 to 28 costs 30.8, layers 1 to 14 cost 4.8, control 3.0 (the control costs BoolQ 14 points).
- Decision: three of four, so the explanation stays an interpretation in the paper.
- The first run stopped at 14:16 with a full GPU memory before the last model; the unchanged program was started again for that model only.
