"""Trains a model on the training questions and lets it answer the other questions."""
import math
import random
import time

import torch
import torch.nn.functional as F

from option_readout.questions import every_option_order, reorder_options
from option_readout.readouts import MOST_OPTIONS, SCORE_OF_MISSING_OPTION
from option_readout.settings import TRAINING_SETTINGS

STEPS_PER_MESSAGE = 50


def make_training_batches(questions, tokenizer, readout, seed, epochs):
    """Every epoch shows all questions once, in a new order. Each batch is a list of (prompt, question) pairs."""
    chance = random.Random(seed)
    batch_size = TRAINING_SETTINGS["batch_size"]
    all_batches = []
    for _ in range(epochs):
        examples = []
        for question in chance.sample(questions, len(questions)):
            question = reorder_options(question, chance.choice(every_option_order(question)))
            examples.append((readout.build_prompt(tokenizer, question), question))
        # Texts of similar length go together, so that little time is lost on filled places.
        examples.sort(key=lambda example: len(example[0].tokens) + chance.random() * 20)
        batches = [examples[start:start + batch_size] for start in range(0, len(examples), batch_size)]
        chance.shuffle(batches)
        all_batches += batches
    return all_batches


def learning_rate_factor(step, number_of_steps):
    """The learning rate grows during the first 5% of the steps and then slowly falls to zero."""
    warm_up_steps = max(1, number_of_steps // 20)
    growing = min(1, (step + 1) / warm_up_steps)
    falling = 0.5 * (1 + math.cos(math.pi * step / number_of_steps))
    return growing * falling


def calculate_loss(score_tables, questions):
    """Cross-entropy loss: small when the correct option gets a high probability."""
    device = score_tables[0].device
    number_of_options = torch.tensor([len(question["options"]) for question in questions], device=device)
    is_missing = torch.arange(MOST_OPTIONS, device=device)[None] >= number_of_options[:, None]
    wanted = torch.zeros(len(questions), MOST_OPTIONS)
    for row, question in enumerate(questions):
        wanted[row, question["correct_option"]] = 1
    wanted = wanted.to(device)
    losses = [F.cross_entropy(scores.masked_fill(is_missing, SCORE_OF_MISSING_OPTION), wanted) for scores in score_tables]
    return sum(losses) / len(losses)


def train(model, readout, tokenizer, questions, lora_weights, seed, epochs, learning_rate, most_steps=None):
    weights = [*lora_weights, *readout.trained_weights]
    batches = make_training_batches(questions, tokenizer, readout, seed, epochs)[:most_steps]
    optimizer = torch.optim.AdamW(weights, lr=learning_rate, weight_decay=TRAINING_SETTINGS["weight_decay"])
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate_factor(step, len(batches)))
    model.train()
    losses, start = [], time.time()
    for step, batch in enumerate(batches, start=1):
        prompts = [prompt for prompt, _ in batch]
        batch_questions = [question for _, question in batch]
        loss = calculate_loss(readout.score_options(model, prompts), batch_questions)
        if not torch.isfinite(loss):
            raise RuntimeError(f"the loss is not a normal number at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if step % STEPS_PER_MESSAGE == 0:
            recent_loss = sum(losses[-STEPS_PER_MESSAGE:]) / STEPS_PER_MESSAGE
            print(f"step {step} of {len(batches)}, loss {recent_loss:.3f}, {time.time() - start:.0f} s", flush=True)
    model.eval()
    return {"steps": len(batches), "seconds": time.time() - start, "losses": losses}


@torch.inference_mode()
def answer_questions(model, readout, tokenizer, questions):
    """Asks every question twice, with the options in two orders.

    Returns for each name of the readout a list with, for every question, the option scores of both orders.
    The scores are always written in the original order of the options.
    """
    asked = []
    for question in questions:
        for order in every_option_order(question):
            asked.append((order, readout.build_prompt(tokenizer, reorder_options(question, order))))
    from_short_to_long = sorted(range(len(asked)), key=lambda number: len(asked[number][1].tokens))
    answers = {name: [None] * len(asked) for name in readout.names}
    for start in range(0, len(asked), readout.questions_at_once):
        numbers = from_short_to_long[start:start + readout.questions_at_once]
        score_tables = readout.score_options(model, [asked[number][1] for number in numbers])
        for name, table in zip(readout.names, score_tables):
            for number, scores in zip(numbers, table.tolist()):
                answers[name][number] = back_to_original_order(scores, asked[number][0])
    return {name: [scores[place:place + 2] for place in range(0, len(scores), 2)] for name, scores in answers.items()}


def back_to_original_order(scores, order):
    original = [0.0] * len(order)
    for place, option in enumerate(order):
        original[option] = scores[place]
    return original
