"""Turns a question into the token numbers that a model reads.

The prompt looks like this:

    <text>

    <instruction>
    A. <first option>
    B. <second option>
    Answer:
"""
from dataclasses import dataclass, field

LETTERS = "ABCD"


@dataclass
class Prompt:
    tokens: list  # Token numbers. For full-text scoring: those of the longest text.
    option_ends: list = field(default_factory=list)  # Place of the last token of each option.
    first_option_token: int = 0  # Place where the list of options begins.
    texts_per_option: list = field(default_factory=list)  # Full-text scoring only: one text for each option.
    shared_length: int = 0  # Full-text scoring only: length of the question, which all texts share.


def build_prompt(tokenizer, question):
    """One text with all options. The letter readout and the option-content readout both use it."""
    text_tokens = tokenizer.encode(f"{question['text']}\n\n", add_special_tokens=False)
    rest = f"{question['instruction']}\n"
    first_option_character = len(rest)
    last_characters = []
    for letter, option in zip(LETTERS, question["options"]):
        rest += f"{letter}. {option}"
        last_characters.append(len(rest) - 1)
        rest += "\n"
    rest += "Answer:"
    encoded = tokenizer(rest, add_special_tokens=False, return_offsets_mapping=True)
    # For each token: the place of its first character, and the place just after its last character.
    character_ranges = encoded["offset_mapping"]

    first_option_token = min(place for place, (_, stop) in enumerate(character_ranges) if stop > first_option_character)
    option_ends = []
    for character in last_characters:
        option_ends.append(max(place for place, (start, stop) in enumerate(character_ranges) if start <= character < stop))

    before = len(text_tokens)
    return Prompt(tokens=text_tokens + encoded["input_ids"],
                  option_ends=[before + place for place in option_ends],
                  first_option_token=before + first_option_token)


def build_full_text_prompt(tokenizer, question):
    """One text per option: the question, then "Answer:" and the option itself."""
    question_tokens = (tokenizer.encode(f"{question['text']}\n\n", add_special_tokens=False)
                       + tokenizer.encode(f"{question['instruction']}\nAnswer:", add_special_tokens=False))
    texts = [question_tokens + tokenizer.encode(f" {option}", add_special_tokens=False) for option in question["options"]]
    return Prompt(tokens=max(texts, key=len), texts_per_option=texts, shared_length=len(question_tokens))


def add_start_token(prompt, start_token):
    """Some models expect a special token before every text. All places move by one."""
    return Prompt(tokens=[start_token, *prompt.tokens],
                  option_ends=[place + 1 for place in prompt.option_ends],
                  first_option_token=prompt.first_option_token + 1)
