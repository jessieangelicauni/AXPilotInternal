"""Tests whether the right option can be read from a layer of an untrained model.

A small classifier looks at the states at the end of the options. It is fitted on training questions and scored on
validation questions of two tasks, COPA and HellaSwag.
"""
import random

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from option_readout.questions import read_questions

TASKS_TO_READ = ("copa", "hellaswag")
PARTS = {"train": 250, "validation": 150}  # Number of questions of each task.
LONGEST_TEXT = 700  # In characters.
CHANCE = 37.5  # Guessing gives 50% on COPA and 25% on HellaSwag.


def choose_short_questions(task, part, a_few=None):
    questions = read_questions(task, part)
    random.Random(7).shuffle(questions)
    return [question for question in questions if len(question["text"]) < LONGEST_TEXT][:a_few or PARTS[part]]


@torch.no_grad()
def read_option_ends(model, prompts):
    """Returns a table: question, option, layer, numbers of the state."""
    layer_outputs = []

    def remember_output(layer, inputs, output):
        states = output[0] if isinstance(output, tuple) else output
        layer_outputs.append(states.float())

    hooks = [layer.register_forward_hook(remember_output) for layer in model.model.layers]
    all_states = []
    for prompt in prompts:
        layer_outputs.clear()
        model.model(input_ids=torch.tensor([prompt.tokens], device=model.device), use_cache=False)
        all_states.append(torch.stack([states[0, prompt.option_ends] for states in layer_outputs], dim=1).cpu())
    for hook in hooks:
        hook.remove()
    return torch.stack(all_states).numpy()


def score_layer(states, answers, task, layer):
    """Fits the classifier on one layer and returns its accuracy on the validation questions."""
    to_fit, right_options = states[task, "train"][:, :, layer - 1], answers[task, "train"]
    to_score = states[task, "validation"][:, :, layer - 1]
    # The average of each place is subtracted, so that the place of an option alone says nothing.
    average = to_fit.mean(axis=0)
    usual_size = to_fit.reshape(-1, to_fit.shape[-1]).std(axis=0) + 1e-6
    to_fit = (to_fit - average) / usual_size
    to_score = (to_score - average) / usual_size
    # The classifier learns from pairs: the state of the right option minus the state of a wrong one.
    pairs = []
    for option_states, right in zip(to_fit, right_options):
        for wrong in range(len(option_states)):
            if wrong != right:
                pairs.append(option_states[right] - option_states[wrong])
    pairs = np.array(pairs)
    labels = np.concatenate([np.ones(len(pairs)), np.zeros(len(pairs))])
    classifier = LogisticRegression(C=1e-3, max_iter=500, fit_intercept=False)
    classifier.fit(np.concatenate([pairs, -pairs]), labels)
    chosen = (to_score @ classifier.coef_[0]).argmax(axis=1)
    return 100 * (chosen == np.array(answers[task, "validation"])).mean()
