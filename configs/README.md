# Settings and rules

| File | Used by |
|---|---|
| `training_settings.json` | all experiments: training settings and number of questions |
| `models.json` | all experiments: names of the models |
| `two_way.json`, `size_and_cut.json`, `half_depth.json` | experiment 1, letter runs |
| `content_readout.json`, `content_readout_qwen3.json` | experiment 1, option-content runs |
| `letter_controls.json`, `collapse_check.json`, `joint_readout.json` | experiment 2 |
| `onset_cuts.json` | experiment 3 |
| `confirm_content.json`, `depth_contrast.json` | experiment 4 |
| `exaone_check.json`, `extra_study.json` | experiment 5 |
| `extra_study.json` | experiment 6 |
| `which_layers.json` | experiment 7 |
| `why_letters.json` | experiment 8 |

Except for the first two, every file holds a **rule**: what result was needed, written down before the experiment ran.
These texts are kept exactly as they were, also where the result was a failure. The dates are in the
table at the end of this page.

For this reason they use some older words and names:

- "cut" means pruned, and "4B/12" means the 4B model with its first 12 layers.
- "whole" means a full model.
- "screen" or "exploratory questions" means the validation questions.
- `two_way.json` and `size_and_cut.json` were written for earlier ideas that were stopped. This paper uses only their
  ordinary letter runs. See `docs/research_history.md`.
- Some texts name files that are no longer here, such as `scripts/run_two_way.py`. They belong to the older code, which is
  on the branch `history`.

## When the rules were written

These are the times at which each file was saved in the Git history of the development work, in 2026 (UTC). That
history is on the branch `history`. "Final text"
is the time of the text that is in this folder. Some rules were changed or extended after the first version.

| File | First version | Final text |
|---|---|---|
| `collapse_check.json` | 26 December, 16:55 | 26 December, 16:55 |
| `confirm_content.json` | 27 December, 05:42 | 27 December, 05:42 |
| `content_readout.json` | 27 December, 03:38 | 27 December, 03:38 |
| `content_readout_qwen3.json` | 27 December, 04:46 | 27 December, 05:08 |
| `depth_contrast.json` | 27 December, 12:32 | 27 December, 12:32 |
| `exaone_check.json` | 27 December, 14:29 | 27 December, 14:29 |
| `extra_study.json` | 27 December, 15:53 | 27 December, 18:37 |
| `half_depth.json` | 26 December, 18:22 | 26 December, 18:22 |
| `joint_readout.json` | 27 December, 09:53 | 27 December, 09:53 |
| `letter_controls.json` | 27 December, 05:34 | 27 December, 05:34 |
| `onset_cuts.json` | 27 December, 08:26 | 27 December, 08:27 |
| `size_and_cut.json` | 26 December, 14:42 | 26 December, 15:57 |
| `two_way.json` | 26 December, 04:48 | 26 December, 05:31 |
| `which_layers.json` | 28 December, 02:26 | 28 December, 02:26 |
| `why_letters.json` | 28 December, 06:17 | 28 December, 06:17 |
