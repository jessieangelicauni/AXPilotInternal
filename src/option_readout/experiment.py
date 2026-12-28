"""Runs one training after another. Every experiment of the paper is a list of `Plan` objects."""
import argparse
import gc
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoTokenizer

from option_readout import models, readouts
from option_readout.frozen_head import answer_with_frozen_head
from option_readout.prompts import add_start_token
from option_readout.questions import (load_test_questions, load_training_and_validation_questions,
                                      remove_repeated_questions, take_a_few)
from option_readout.settings import MODELS, RESULTS_FOLDER, RUNS_FOLDER, TRAINING_SETTINGS, write_json
from option_readout.training import answer_questions, train

# The length of a question depends on the tokenizer. With one shared tokenizer all models get the same questions.
SHARED_TOKENIZER = "Qwen/Qwen3-0.6B"


@dataclass
class Plan:
    """Everything that is needed to train and test one model."""
    result_file: str  # For example "confirm_content/qwen3_1.7B_14_content_s1.json".
    model: str  # A name from configs/models.json.
    layers: object  # 14 means the first 14 layers. A list names the layers. None keeps all layers.
    readout: str  # "letter", "content", "both", "full_text" or "frozen".
    seed: int = 0
    use_test_questions: bool = False  # False: answer the validation questions.
    use_shared_tokenizer: bool = False  # True: choose the questions with the shared tokenizer.
    use_start_token: bool = False
    train_letter_patterns: bool = False
    epochs: int = TRAINING_SETTINGS["epochs"]
    learning_rate: float = TRAINING_SETTINGS["learning_rate"]
    save_weights: bool = False
    penalties: tuple = ()  # Only for the frozen head.


def make_readout(plan, model, tokenizer, letter_patterns):
    reads_both_ways = MODELS[plan.model]["reads_both_ways"]
    if plan.readout == "letter":
        readout = readouts.letter_readout(letter_patterns, reads_both_ways, plan.train_letter_patterns)
    elif plan.readout == "content":
        readout = readouts.content_readout(model)
    elif plan.readout == "both":
        readout = readouts.letter_and_content_readout(model, letter_patterns)
    elif plan.readout == "full_text":
        readout = readouts.full_text_readout()
    else:
        raise ValueError(f"unknown readout {plan.readout}")
    if plan.use_start_token:
        build_without_start = readout.build_prompt
        start_token = tokenizer.bos_token_id
        readout.build_prompt = lambda *parts: add_start_token(build_without_start(*parts), start_token)
    return readout


def load_questions(plan, tokenizer, a_few=None):
    if plan.use_shared_tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(SHARED_TOKENIZER)
    training, validation = load_training_and_validation_questions(tokenizer)
    test = []
    if plan.use_test_questions:
        test = load_test_questions(tokenizer)
        training = remove_repeated_questions(training, test)
    if a_few:
        training, validation, test = (take_a_few(part, a_few) if part else part for part in (training, validation, test))
    return training, validation, test


def save_result(file, questions, answers, training_record):
    content = {"id": [question["id"] for question in questions],
               "task": [question["task"] for question in questions],
               "answer": [question["correct_option"] for question in questions],
               "training": training_record}
    if len(answers) == 1:
        content["logits"] = next(iter(answers.values()))
    else:
        content |= answers
    write_json(file, content)
    print(f"wrote {file}", flush=True)


def save_weights(file, model, readout):
    """Keeps the trained weights, so that a later experiment can look inside the model."""
    lora = {name: weight.detach().to("cpu", torch.float16) for name, weight in models.trained_weights(model).items()}
    head = readout.trained_weights[0].detach().to("cpu", torch.float16) if readout.trained_weights else None
    torch.save({"head": head, "lora": lora}, file.with_suffix(".pt"))


def run_plan(plan, options):
    """Loads the model, trains it, lets it answer the questions and saves the scores."""
    file = options.runs / plan.result_file
    if file.exists():
        print(f"{plan.result_file} is already finished")
        return
    torch.manual_seed(plan.seed)
    model, tokenizer, letter_patterns = models.load_model(plan.model, plan.layers, options.device)
    training, validation, test = load_questions(plan, tokenizer, options.a_few_questions)
    questions = test if plan.use_test_questions else validation
    print(f"{plan.result_file}: {len(training)} training questions, {len(questions)} questions to answer", flush=True)

    # Full-text scoring predicts words, and a model must not see the words that it has to predict.
    if MODELS[plan.model]["reads_both_ways"] and plan.readout != "full_text":
        models.let_attention_read_both_ways(model)

    if plan.readout == "frozen":
        answers, training_record = answer_with_frozen_head(model, tokenizer, training, validation, questions, plan.penalties)
        answers = {"frozen": answers}
    else:
        lora_weights = models.add_lora(model)
        models.save_memory_in_training(model)
        readout = make_readout(plan, model, tokenizer, letter_patterns)
        training_record = train(model, readout, tokenizer, training, lora_weights, plan.seed,
                                plan.epochs, plan.learning_rate, options.most_steps)
        empty_graphics_memory()
        if plan.save_weights:
            file.parent.mkdir(parents=True, exist_ok=True)
            save_weights(file, model, readout)
        answers = answer_questions(model, readout, tokenizer, questions)
    save_result(file, questions, answers, training_record)


def run_plans(plans, options):
    for plan in plans:
        if options.only in plan.result_file:
            run_plan(plan, options)
            empty_graphics_memory()


def empty_graphics_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def read_options(description, commands=("run", "report")):
    """Reads what was typed after the name of the script."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=commands)
    parser.add_argument("--device", default="cuda", help="cuda (graphics card) or cpu")
    parser.add_argument("--only", default="", help="run only the plans whose file name contains this text")
    parser.add_argument("--runs", type=Path, default=RUNS_FOLDER, help="folder for new runs")
    parser.add_argument("--results", type=Path, default=RESULTS_FOLDER,
                        help="folder that `report` reads; use --results runs for your own runs")
    parser.add_argument("--a-few-questions", type=int, help="for a quick check only: use about this many questions")
    parser.add_argument("--most-steps", type=int, help="for a quick check only: stop training after this many steps")
    return parser.parse_args()
