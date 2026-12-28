"""The ways to take an answer out of a model. Each one gives a score to every option; the highest score wins.

letter      compare the state of the last token of the prompt with the patterns of the letters A, B, C and D
content     compare the state at the end of each option with one learned list of numbers
both        letter and content from the same run through the model
full_text   write each option after "Answer:" in its own text and measure how probable its words are

A state is the list of numbers that the last layer of the model gives for one token.
"""
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from option_readout.models import hidden_size
from option_readout.prompts import build_full_text_prompt, build_prompt

MOST_OPTIONS = 4
SCORE_OF_MISSING_OPTION = -1e4  # So low that an option that does not exist is never chosen.


@dataclass
class Readout:
    names: tuple  # The names of the score tables that `score_options` returns.
    build_prompt: Callable  # Turns a question into a prompt.
    score_options: Callable  # score_options(model, prompts) returns a list with one score table per name.
    trained_weights: list  # Weights of the readout itself that are trained together with the model.
    questions_at_once: int = 16  # How many questions are answered together after training.


# ---------- Run the model ----------

def fill_to_same_length(token_lists, device):
    """Puts texts of different length into one table. Shorter texts are filled up with zeros at the end.

    Also returns a mask that is 1 for a real token and 0 for a filled place, and the real lengths.
    """
    lengths = torch.tensor([len(tokens) for tokens in token_lists], device=device)
    table = torch.zeros(len(token_lists), int(lengths.max()), dtype=torch.long, device=device)
    for row, tokens in enumerate(token_lists):
        table[row, :len(tokens)] = torch.tensor(tokens, device=device)
    mask = (torch.arange(table.shape[1], device=device)[None] < lengths[:, None]).long()
    return table, mask, lengths


def read_prompts(model, prompts, use_mask=True):
    """Runs the model once. Returns the state of every token, and the place of the last token of every prompt."""
    device = model.device
    tokens, mask, lengths = fill_to_same_length([prompt.tokens for prompt in prompts], device)
    mask = mask if use_mask else None
    states = model.model(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
    return states, lengths - 1


def place_option_ends(prompts, device):
    """A table with the last token of every option, and a table that says which options are missing."""
    option_ends = torch.zeros(len(prompts), MOST_OPTIONS, dtype=torch.long, device=device)
    is_missing = torch.ones(len(prompts), MOST_OPTIONS, dtype=torch.bool, device=device)
    for row, prompt in enumerate(prompts):
        number_of_options = len(prompt.option_ends)
        option_ends[row, :number_of_options] = torch.tensor(prompt.option_ends, device=device)
        is_missing[row, :number_of_options] = False
    return option_ends, is_missing


# ---------- Turn states into scores ----------

def score_letters(states, last_tokens, letter_patterns):
    rows = torch.arange(len(states), device=states.device)
    return states[rows, last_tokens].float() @ letter_patterns.T


def score_contents(states, prompts, content_pattern):
    option_ends, is_missing = place_option_ends(prompts, states.device)
    rows = torch.arange(len(prompts), device=states.device)[:, None]
    option_states = states[rows, option_ends].float()
    return (option_states @ content_pattern).masked_fill(is_missing, SCORE_OF_MISSING_OPTION)


# ---------- The four readouts ----------

def letter_readout(letter_patterns, reads_both_ways, train_patterns=False):
    if train_patterns:
        letter_patterns = nn.Parameter(letter_patterns.clone())

    def score_options(model, prompts):
        # A model that reads only from left to right never sees the filled places after the last token.
        states, last_tokens = read_prompts(model, prompts, use_mask=reads_both_ways)
        return [score_letters(states, last_tokens, letter_patterns)]

    return Readout(("letter",), build_prompt, score_options, [letter_patterns] if train_patterns else [])


def content_readout(model):
    content_pattern = nn.Parameter(torch.zeros(hidden_size(model), device=model.device))

    def score_options(model, prompts):
        states, _ = read_prompts(model, prompts)
        return [score_contents(states, prompts, content_pattern)]

    return Readout(("content",), build_prompt, score_options, [content_pattern])


def letter_and_content_readout(model, letter_patterns):
    content_pattern = nn.Parameter(torch.zeros(hidden_size(model), device=model.device))

    def score_options(model, prompts):
        states, last_tokens = read_prompts(model, prompts)
        return [score_letters(states, last_tokens, letter_patterns), score_contents(states, prompts, content_pattern)]

    return Readout(("letter", "content"), build_prompt, score_options, [content_pattern])


def full_text_readout():
    return Readout(("full_text",), build_full_text_prompt, score_full_texts, [], questions_at_once=8)


def score_full_texts(model, prompts):
    """The score of an option is the average log probability of its words after the question."""
    texts, owners = [], []
    for row, prompt in enumerate(prompts):
        for option, text in enumerate(prompt.texts_per_option):
            texts.append(text)
            owners.append((row, option, prompt.shared_length))
    tokens, mask, _ = fill_to_same_length(texts, model.device)
    states = model.model(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
    word_table = model.get_input_embeddings().weight  # The same table is used as the output layer.

    def average_log_probability(states_before_words, words):
        return -F.cross_entropy((states_before_words @ word_table.T).float(), words)

    missing = torch.full((), SCORE_OF_MISSING_OPTION, device=model.device)
    scores = [[missing] * MOST_OPTIONS for _ in prompts]
    for number, (text, (row, option, shared_length)) in enumerate(zip(texts, owners)):
        # The state of a token predicts the next token, so the states start one place earlier than the words.
        states_before_words = states[number, shared_length - 1:len(text) - 1]
        words = tokens[number, shared_length:len(text)]
        # `checkpoint` saves memory in training and does not change the result.
        scores[row][option] = checkpoint(average_log_probability, states_before_words, words, use_reentrant=False)
    return [torch.stack([torch.stack(row_scores) for row_scores in scores])]
