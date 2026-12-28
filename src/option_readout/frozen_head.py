"""The frozen head: the language model is not trained, and only one small list of numbers is fitted on its states."""
import time

import numpy as np
import torch
import torch.nn.functional as F

from option_readout.prompts import build_prompt
from option_readout.questions import TASKS, every_option_order, reorder_options
from option_readout.readouts import MOST_OPTIONS, SCORE_OF_MISSING_OPTION, read_prompts
from option_readout.models import hidden_size
from option_readout.training import back_to_original_order


@torch.no_grad()
def read_option_states(model, tokenizer, questions, questions_at_once=16):
    """The state at the end of every option, for both option orders. Also the correct place and the number of options."""
    asked = [reorder_options(question, order) for question in questions for order in every_option_order(question)]
    prompts = [build_prompt(tokenizer, question) for question in asked]
    option_states = torch.zeros(len(prompts), MOST_OPTIONS, hidden_size(model))
    from_short_to_long = sorted(range(len(prompts)), key=lambda number: len(prompts[number].tokens))
    for start in range(0, len(prompts), questions_at_once):
        numbers = from_short_to_long[start:start + questions_at_once]
        states, _ = read_prompts(model, [prompts[number] for number in numbers])
        states = states.float().cpu()
        for row, number in enumerate(numbers):
            option_ends = prompts[number].option_ends
            option_states[number, :len(option_ends)] = states[row, option_ends]
    correct_places = torch.tensor([question["correct_option"] for question in asked])
    number_of_options = torch.tensor([len(question["options"]) for question in asked])
    return option_states, correct_places, number_of_options


def hide_missing_options(scores, number_of_options):
    is_missing = torch.arange(MOST_OPTIONS, device=scores.device)[None] >= number_of_options.to(scores.device)[:, None]
    return scores.masked_fill(is_missing, SCORE_OF_MISSING_OPTION)


def fit_pattern(states, correct_places, number_of_options, penalty, most_steps=300, history_size=20, letters=False):
    """Finds the numbers that give the correct option the highest score. The penalty keeps the numbers small.

    With `letters` one list of numbers per letter is fitted instead of one list for all options.
    """
    shape = (states.shape[-1], MOST_OPTIONS) if letters else states.shape[-1]
    pattern = torch.zeros(shape, device=states.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([pattern], max_iter=most_steps, history_size=history_size, line_search_fn="strong_wolfe")

    def measure_error():
        optimizer.zero_grad()
        scores = hide_missing_options(states @ pattern, number_of_options)
        error = F.cross_entropy(scores, correct_places) + penalty * pattern.square().sum()
        error.backward()
        return error

    optimizer.step(measure_error)
    return pattern.detach()


def answer_with_frozen_head(model, tokenizer, training, validation, test, penalties):
    """Fits the head on the training questions, chooses the penalty on the validation questions, answers the test."""
    start = time.time()
    states, correct_places, number_of_options = read_option_states(model, tokenizer, training)
    # Every number is divided by its usual size, so that one penalty fits all numbers.
    usual_size = states.flatten(0, 1).square().mean(0).sqrt() + 1e-6
    states = (states / usual_size).to(model.device)
    validation_states, validation_places, validation_sizes = read_option_states(model, tokenizer, validation)
    validation_states = validation_states / usual_size
    task_of_row = np.repeat([question["task"] for question in validation], 2)

    best_accuracy, best_penalty, best_pattern = -1, None, None
    for penalty in penalties:
        pattern = fit_pattern(states, correct_places.to(model.device), number_of_options, penalty).cpu()
        chosen = hide_missing_options(validation_states @ pattern, validation_sizes).argmax(-1)
        is_right = (chosen == validation_places).numpy()
        accuracy = 100 * np.mean([is_right[task_of_row == task].mean() for task in TASKS if (task_of_row == task).any()])
        print(f"penalty {penalty}: {accuracy:.1f}% on the validation questions", flush=True)
        if accuracy > best_accuracy:
            best_accuracy, best_penalty, best_pattern = accuracy, penalty, pattern

    test_states, _, test_sizes = read_option_states(model, tokenizer, test)
    scores = hide_missing_options(test_states / usual_size @ best_pattern, test_sizes).tolist()
    answers = []
    for number, question in enumerate(test):
        both_orders = scores[2 * number:2 * number + 2]
        answers.append([back_to_original_order(row, order) for row, order in zip(both_orders, every_option_order(question))])
    training_record = {"penalty": best_penalty, "exploratory": best_accuracy, "seconds": time.time() - start, "losses": []}
    return answers, training_record
