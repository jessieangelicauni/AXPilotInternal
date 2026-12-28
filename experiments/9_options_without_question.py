"""Experiment 9: how much can a model answer without seeing the question? (limitations in the paper)

    python experiments/9_options_without_question.py run

Some wrong options look strange even without the question. Qwen3.5-4B with 12 layers is not trained here. A small
classifier reads the end of every option, once with the question in the prompt and once with each option alone.
"""
from option_readout.experiment import read_options
from option_readout.layer_probe import CHANCE, PARTS, TASKS_TO_READ, choose_short_questions, read_option_ends, score_layer
from option_readout.models import load_model
from option_readout.prompts import Prompt, build_prompt

MODEL, LAYERS = "qwen3.5_4B", 12


def read_with_question(model, tokenizer, questions):
    return read_option_ends(model, [build_prompt(tokenizer, question) for question in questions])


def read_without_question(model, tokenizer, questions):
    number_of_options = len(questions[0]["options"])
    prompts = []
    for question in questions:
        for option in question["options"]:
            tokens = tokenizer.encode(f"A. {option}", add_special_tokens=False)
            prompts.append(Prompt(tokens=tokens, option_ends=[len(tokens) - 1]))
    states = read_option_ends(model, prompts)
    return states.reshape(len(questions), number_of_options, *states.shape[2:])


def run(options):
    model, tokenizer, _ = load_model(MODEL, LAYERS, options.device)
    model.float()
    for label, read in (("with the question", read_with_question), ("options alone", read_without_question)):
        states, answers = {}, {}
        for task in TASKS_TO_READ:
            for part in PARTS:
                questions = choose_short_questions(task, part, options.a_few_questions)
                states[task, part] = read(model, tokenizer, questions)
                answers[task, part] = [question["correct_option"] for question in questions]
        accuracy = {task: score_layer(states, answers, task, LAYERS) for task in TASKS_TO_READ}
        by_task = ", ".join(f"{task} {value:.1f}%" for task, value in accuracy.items())
        print(f"{label}: {sum(accuracy.values()) / len(accuracy):.1f}% ({by_task}). Guessing gives {CHANCE}%.", flush=True)


if __name__ == "__main__":
    run(read_options(__doc__, commands=("run",)))
