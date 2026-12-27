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
