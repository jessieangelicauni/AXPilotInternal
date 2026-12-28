"""Loads the questions of the five Korean tasks.

Every question is a dictionary:
    id              a name such as "copa-test-12"
    task            one of the five tasks
    text            the passage or sentence to read
    instruction     what is asked about the text
    options         the possible answers
    correct_option  the place of the right answer in `options`, counted from 0
"""
import csv
import json
import random
from functools import lru_cache
from pathlib import Path

from option_readout.prompts import build_prompt
from option_readout.settings import TRAINING_SETTINGS

TASKS = ("kmmlu", "boolq", "copa", "hellaswag", "wic")
NO_OR_YES = ["아니오", "예"]


@lru_cache
def download_dataset(name, file_patterns):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name, repo_type="dataset", allow_patterns=list(file_patterns)))


def read_kmmlu(part):
    folder = download_dataset("HAERAE-HUB/KMMLU", ("data/*-train.csv", "data/*-test.csv")) / "data"
    rows = []
    for file in sorted(folder.glob(f"*-{part}.csv")):
        with open(file, encoding="utf-8") as opened_file:
            for row in csv.DictReader(opened_file):
                if row["answer"] in ("1", "2", "3", "4"):
                    rows.append(row)
    return rows


def read_kobest(task, part):
    folder = download_dataset("skt/kobest_v1", ("*/train.jsonl", "*/validation.jsonl", "*/test.jsonl"))
    with open(folder / task / f"{part}.jsonl", encoding="utf-8") as opened_file:
        return [json.loads(line) for line in opened_file]


def make_question(task, row):
    """Gives a row of any dataset the same simple form."""
    if task == "kmmlu":
        text = row["question"]
        instruction = "정답을 고르세요."
        options = [row["A"], row["B"], row["C"], row["D"]]
        correct_option = int(row["answer"]) - 1
    elif task == "boolq":
        text = row["paragraph"]
        instruction = row["question"]
        options = NO_OR_YES
        correct_option = row["label"]
    elif task == "copa":
        text = row["premise"]
        instruction = f"이 문장의 {row['question']}로 알맞은 것을 고르세요."
        options = [row["alternative_1"], row["alternative_2"]]
        correct_option = row["label"]
    elif task == "hellaswag":
        text = row["context"]
        instruction = "이어질 문장으로 알맞은 것을 고르세요."
        options = [row["ending_1"], row["ending_2"], row["ending_3"], row["ending_4"]]
        correct_option = row["label"]
    else:
        text = f"{row['context_1']}\n{row['context_2']}"
        instruction = f"두 문장에서 '{row['word']}'의 뜻이 같습니까?"
        options = NO_OR_YES
        correct_option = row["label"]
    return {"task": task, "text": text, "instruction": instruction, "options": options, "correct_option": correct_option}


def read_questions(task, part):
    """All questions of one dataset file, in the order of the file."""
    rows = read_kmmlu(part) if task == "kmmlu" else read_kobest(task, part)
    return [make_question(task, row) for row in rows]


def full_text(question):
    """The whole question as one text. Two questions with the same text are the same question."""
    return "|".join([question["text"], question["instruction"], *question["options"]])


def choose_questions(task, part, how_many, tokenizer, name_of_part):
    """Shuffles a dataset file and takes the first questions that are new and not too long."""
    questions = read_questions(task, part)
    random.Random(f"{TRAINING_SETTINGS['question_shuffle_seed']}-{task}-{part}").shuffle(questions)
    chosen, texts_seen = [], set()
    for question in questions:
        if len(chosen) == how_many:
            break
        text = full_text(question)
        if text in texts_seen:
            continue
        if len(build_prompt(tokenizer, question).tokens) > TRAINING_SETTINGS["longest_prompt_in_tokens"]:
            continue
        texts_seen.add(text)
        chosen.append({**question, "id": f"{task}-{name_of_part}-{len(chosen)}"})
    return chosen


def remove_repeated_questions(questions, other_questions):
    """Leaves out every question that is also in the other list."""
    other_texts = {full_text(question) for question in other_questions}
    return [question for question in questions if full_text(question) not in other_texts]


def load_training_and_validation_questions(tokenizer):
    training_size = TRAINING_SETTINGS["training_questions"]
    validation_size = TRAINING_SETTINGS["validation_questions"]
    training, validation = [], []
    for task in TASKS:
        if task == "kmmlu":
            # KMMLU has no large validation file, so both parts come from different places of its training file.
            start = TRAINING_SETTINGS["first_kmmlu_validation_question"]
            questions = choose_questions(task, "train", start + validation_size[task], tokenizer, "train")
            training += questions[:training_size[task]]
            validation += questions[start:]
        else:
            training += choose_questions(task, "train", training_size[task], tokenizer, "train")
            validation += choose_questions(task, "validation", validation_size[task], tokenizer, "dev")
    return remove_repeated_questions(training, validation), validation


def load_test_questions(tokenizer):
    test = []
    for task in TASKS:
        # The first KMMLU test questions were used in an earlier study, so they are skipped.
        start = TRAINING_SETTINGS["first_kmmlu_test_question"] if task == "kmmlu" else 0
        how_many = start + TRAINING_SETTINGS["test_questions"][task]
        test += choose_questions(task, "test", how_many, tokenizer, "test")[start:]
    return test


def every_option_order(question):
    """The two orders in which the options are shown: as given, and moved by one place."""
    number_of_options = len(question["options"])
    return [list(range(number_of_options)), [*range(1, number_of_options), 0]]


def reorder_options(question, order):
    """The same question with its options in another order."""
    return {**question,
            "options": [question["options"][option] for option in order],
            "correct_option": order.index(question["correct_option"])}


def take_a_few(questions, how_many):
    """A small sample from the whole list, for a quick check of the code."""
    return questions[::max(1, len(questions) // how_many)]
