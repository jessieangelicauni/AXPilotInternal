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
These texts are kept exactly as they were, also where the result was a failure. The Git history shows when each one was
added.

For this reason they use some older words and names:

- "cut" means pruned, and "4B/12" means the 4B model with its first 12 layers.
- "whole" means a full model.
- "screen" or "exploratory questions" means the validation questions.
- `two_way.json` and `size_and_cut.json` were written for earlier ideas that were stopped. This paper uses only their
  ordinary letter runs. See `docs/research_history.md`.
- Some texts name files that are no longer here, such as `scripts/run_two_way.py`. They are in the Git history, in
  commit `a787dcc` and before.
