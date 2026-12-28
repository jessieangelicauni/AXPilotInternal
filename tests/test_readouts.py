"""Checks prompts, readouts and training with a tiny model. Nothing is downloaded."""
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from option_readout import models, readouts
from option_readout.prompts import add_start_token, build_full_text_prompt, build_prompt
from option_readout.questions import every_option_order, reorder_options, remove_repeated_questions
from option_readout.training import answer_questions, back_to_original_order, train

QUESTION = {"id": "copa-test-0", "task": "copa", "text": "The street is wet.", "instruction": "What was the cause?",
            "options": ["rain", "sunshine"], "correct_option": 0}
FOUR_OPTIONS = {**QUESTION, "id": "hellaswag-test-0", "options": ["one", "two", "three", "four"], "correct_option": 2}


class LetterByLetterTokenizer:
    """Every character is one token."""

    def encode(self, text, add_special_tokens=False):
        return [ord(character) % 128 for character in text]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        return {"input_ids": self.encode(text), "offset_mapping": [(place, place + 1) for place in range(len(text))]}


TOKENIZER = LetterByLetterTokenizer()


@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=128, hidden_size=16, intermediate_size=32, num_hidden_layers=4, num_attention_heads=2,
                         num_key_value_heads=2, head_dim=8, tie_word_embeddings=True)
    return Qwen3ForCausalLM(config).eval()


def test_prompt_marks_the_end_of_every_option():
    prompt = build_prompt(TOKENIZER, QUESTION)
    text = "The street is wet.\n\nWhat was the cause?\nA. rain\nB. sunshine\nAnswer:"
    assert prompt.tokens == TOKENIZER.encode(text)
    assert [text[:place + 1].split()[-1] for place in prompt.option_ends] == ["rain", "sunshine"]
    assert text[prompt.first_option_token:].startswith("A. rain")


def test_start_token_moves_every_place_by_one():
    before = build_prompt(TOKENIZER, QUESTION)
    after = add_start_token(before, 7)
    assert after.tokens == [7, *before.tokens]
    assert after.option_ends == [place + 1 for place in before.option_ends]


def test_full_text_prompt_has_one_text_per_option():
    prompt = build_full_text_prompt(TOKENIZER, QUESTION)
    assert len(prompt.texts_per_option) == 2
    assert prompt.texts_per_option[0][prompt.shared_length:] == TOKENIZER.encode(" rain")


def test_scores_return_to_the_original_order():
    for order in every_option_order(FOUR_OPTIONS):
        moved = reorder_options(FOUR_OPTIONS, order)
        assert moved["options"][moved["correct_option"]] == "three"
        scores = [len(option) for option in moved["options"]]
        assert back_to_original_order(scores, order) == [3, 3, 5, 4]


def test_repeated_questions_are_removed():
    assert remove_repeated_questions([QUESTION, FOUR_OPTIONS], [{**QUESTION, "id": "other"}]) == [FOUR_OPTIONS]


def test_keep_layers_keeps_the_chosen_layers_in_order(tiny_model):
    wanted = [tiny_model.model.layers[layer] for layer in (0, 1, 3)]
    models.keep_layers(tiny_model, [0, 1, 3])
    assert list(tiny_model.model.layers) == wanted
    assert tiny_model.config.num_hidden_layers == 3


def test_a_missing_option_is_never_chosen(tiny_model):
    prompts = [build_prompt(TOKENIZER, question) for question in (QUESTION, FOUR_OPTIONS)]
    scores = readouts.content_readout(tiny_model).score_options(tiny_model, prompts)[0]
    assert scores[0].tolist() == [0, 0, readouts.SCORE_OF_MISSING_OPTION, readouts.SCORE_OF_MISSING_OPTION]
    assert scores[1].tolist() == [0, 0, 0, 0]


def test_a_longer_neighbour_does_not_change_the_scores(tiny_model):
    letter_patterns = torch.randn(4, 16)
    readout = readouts.letter_readout(letter_patterns, reads_both_ways=False)
    longer = {**QUESTION, "text": QUESTION["text"] * 3}
    short_prompt, long_prompt = build_prompt(TOKENIZER, QUESTION), build_prompt(TOKENIZER, longer)
    alone = readout.score_options(tiny_model, [short_prompt])[0]
    together = readout.score_options(tiny_model, [short_prompt, long_prompt])[0]
    assert torch.allclose(alone[0], together[0], atol=1e-5)


@pytest.mark.parametrize("kind", ["letter", "content", "both", "full_text"])
def test_every_readout_learns_two_questions(tiny_model, kind):
    lora_weights = models.add_lora(tiny_model)
    letter_patterns = torch.randn(4, 16)
    readout = {
        "letter": lambda: readouts.letter_readout(letter_patterns, False, train_patterns=True),
        "content": lambda: readouts.content_readout(tiny_model),
        "both": lambda: readouts.letter_and_content_readout(tiny_model, letter_patterns),
        "full_text": readouts.full_text_readout,
    }[kind]()
    questions = [QUESTION, FOUR_OPTIONS]
    record = train(tiny_model, readout, TOKENIZER, questions, lora_weights, seed=0, epochs=40, learning_rate=0.01)
    assert record["steps"] == 40
    assert record["losses"][-1] < record["losses"][0]
    answers = answer_questions(tiny_model, readout, TOKENIZER, questions)
    assert set(answers) == set(readout.names)
    for scores in answers.values():
        assert [len(both_orders[0]) for both_orders in scores] == [2, 4]
