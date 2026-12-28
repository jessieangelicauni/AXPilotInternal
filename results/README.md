# Results

Every trained model answered every question twice, with the options in two orders. The files here hold the option that
the model chose. This is enough to calculate every accuracy in the paper again.

| Name | Content |
|---|---|
| `reports/` | The finished reports as text. `python experiments/4_final_test.py report` makes them again. |
| `test_questions.json`, `validation_questions.json` | Number, task and correct option of every question. No question text. |
| all other folders | One file per trained model |

A file name such as `confirm_content/qwen3_1.7B_14_content_s1.json` means: Qwen3-1.7B with its first 14 layers, read by
option content, training run (seed) 1. In a file, `chosen` holds the chosen option for both option orders, counted from
0, and `training` holds the time and the loss. `latency.json` files hold measured times.

| Folder | Experiment |
|---|---|
| `two_way`, `size_and_cut`, `half_depth` | 1, by letter |
| `content_readout`, `content_qwen3` | 1, by option content |
| `letter_controls`, `collapse_check`, `joint_readout` | 2 |
| `onset_cuts` | 3 |
| `confirm_content` | 4, and compared again in 6 and 7 |
| `exaone_check`, `extra_study` | 5 and 6 |
| `which_layers` | 7 |
| `why_letters` | 8 |

The full files, with the exact score of every option, are on the branch `history`, in the folder
`research/laptop_results/`.
`tools/pack_results.py` makes the small files from them.

## Good to know when reading the results

- **Results that did not support the idea are included.** Two of three pairs missed the speed rule, no model gained
  from training both readouts together, and only 5 of 8 failures were predicted.
- **EXAONE was tested twice.** The planned runs in experiment 4 left out its start token, and one of the three runs
  stayed at guessing. A check showed that the missing token was one cause. The runs with the token (experiment 5) were
  added after that. Both are reported here.
- **HyperCLOVA X with 12 layers** was added after the training losses of EXAONE had turned out high, but before any
  test accuracy was known.
- **The full HyperCLOVA X** was run without its start token, so it is not an exact pair of the pruned one.
- **Validation results come from one training run** per model. Only experiments 4 to 7 use three runs and the closed
  test questions.
- **Memory limits.** Some runs were allowed 80% of the graphics memory and others 70%. This does not change the
  calculation.
- **Times** in `size_and_cut/latency.json` and `half_depth/latency.json` were measured on models with random weights
  and without a readout. The paper uses the times in `confirm_content` and `extra_study`.
