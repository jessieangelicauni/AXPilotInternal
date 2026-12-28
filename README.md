# Option-Content Readout for Pruned Language Models in Korean Decision Tasks

Code, settings and results of the paper by Jessie Angelica and Hasanul Fahmi Zuhri.

## The idea in short

A language model is a stack of layers. A model becomes faster when its upper layers are removed. After that, it often
fails at multiple-choice questions: it can no longer name the right letter (A, B, C or D).

This repository shows that such a pruned model still knows much of the answer. If the answer is read at the end of each
option, and not as a letter, the accuracy comes back in part. The model still reads the question only once.

| Pruned model | Layers kept | By letter | By option content |
|---|---|---|---|
| Qwen3-1.7B | 14 of 28 | 40.5% | **63.8%** |
| Qwen3.5-4B | 12 of 32 | 44.9% | **76.0%** |
| Qwen3.5-2B | 12 of 24 | 70.6% | **73.3%** |
| HyperCLOVA X 0.5B | 12 of 24 | 40.5% | **64.6%** |
| Kanana 1.5 2.1B | 16 of 32 | 40.6% | **75.5%** |
| EXAONE-4.0-1.2B | 15 of 30 | 48.4% | **63.4%** |

Mean accuracy on 6,164 closed test questions from five Korean tasks, averaged over three training runs. Guessing gives
about 40%. Full models do not gain: for them the letter is 1 to 2 points better.

## What is in this repository

| Folder | Content |
|---|---|
| `experiments/` | One script for each experiment of the paper |
| `src/option_readout/` | The code that all experiments share |
| `configs/` | Settings, and the rule for success of each experiment, written before it ran |
| `results/` | The answers of every trained model, and the reports made from them |
| `manuscript/` | The paper in LaTeX and PDF |
| `docs/research_history.md` | Ideas that were tried before this paper and why they stopped |
| `tests/` | Quick checks of the code |
| `tools/` | Small helpers for the results and the references |

The shared code is easiest to read in this order:

1. `questions.py` loads the questions.
2. `prompts.py` writes a question as one text for the model.
3. `models.py` loads a model, removes layers and adds LoRA.
4. `readouts.py` turns the numbers inside the model into a score for each option. **This is the method of the paper.**
5. `training.py` trains the model and lets it answer questions.
6. `experiment.py` puts these steps together.
7. `results.py` calculates accuracies, differences and confidence intervals.

`frozen_head.py`, `layer_probe.py` and `timing.py` are used by single experiments only.

## Install

Python 3.10 or newer is needed. Install the [PyTorch](https://pytorch.org) version for your graphics card first.

    pip install -r requirements.txt
    pip install -e .
    python -m pytest

## See the numbers of the paper again

This needs no graphics card and no training. Each report takes less than a minute.

    python experiments/4_final_test.py report

| Script | Question | In the paper |
|---|---|---|
| `1_first_comparison.py` | Letter or option content? | Tables 3 and 4 |
| `2_letter_controls.py` | Can a simpler change rescue the letters? | Table 5 |
| `3_predict_failures.py` | Can we predict which models fail? (No.) | Table 9 |
| `4_final_test.py` | Does the result hold on closed test questions? | Table 6 |
| `5_korean_models.py` | Does it hold for models made in Korea? | Table 6 |
| `6_other_readouts.py` | Is it better than other ways without letters? | Table 8 |
| `7_which_layers.py` | Does it matter which layers are removed? | Table 7 |
| `8_why_letters_fail.py` | Where does the answer get lost? | Discussion |
| `9_options_without_question.py` | How much can be guessed without the question? | Limitations |

The finished reports are in `results/reports/`.

## Train the models again

    python experiments/4_final_test.py run
    python experiments/4_final_test.py report --results runs

`run` skips models that are already finished, so it can be stopped and started again. Use `--only qwen3_1.7B` to train
one model only. A quick check of the code needs a few questions and steps:

    python experiments/4_final_test.py run --only qwen3_1.7B_14_content_s1 --a-few-questions 10 --most-steps 2 --runs runs/quick_check

All models were trained on one laptop with an RTX 5050 graphics card (8 GB). The trainings of the paper take about
21 hours together. The models and datasets are downloaded from Hugging Face the first time. New trainings can differ
slightly from the published ones, because graphics cards do not calculate in exactly the same way every time.

## Data and models

Only public data is used. No question text is stored in this repository, only question numbers and answers.

- [KMMLU](https://huggingface.co/datasets/HAERAE-HUB/KMMLU) (licence CC BY-ND 4.0)
- [KoBEST](https://huggingface.co/datasets/skt/kobest_v1) (licence CC BY-SA 4.0)
- The models are listed in `configs/models.json`. Each model has its own licence on its Hugging Face page.
