"""Joint prompt construction for one-pass Qwen choice scoring."""

import torch

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
PROMPT_VERSION = "joint-choice-v2-segments"


# Membuat satu prompt yang berisi passage, pertanyaan, dan semua pilihan sekaligus.
def make_prompt(state, question, options):
    if not isinstance(state, str) or not state.strip():
        raise ValueError("state must be nonempty text")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be nonempty text")
    if not isinstance(options, list) or not 2 <= len(options) <= len(LETTERS):
        raise ValueError("each request needs 2 to 26 answers")
    if any(not isinstance(answer, str) or not answer.strip() for answer in options):
        raise ValueError("answers must be nonempty text")
    if len(set(options)) != len(options):
        raise ValueError("duplicate answers need a separate protocol")
    lines = [
        "Read the passage and choose one answer.",
        "Passage:",
        state,
        "",
        "Question:",
        question,
        "Options:",
    ]
    for index, answer in enumerate(options):
        lines.append(LETTERS[index] + ". " + answer)
    lines.append("Answer:")
    return "\n".join(lines)


# Menandai passage, pertanyaan, dan tiap opsi agar ringkasan konteks tidak melewati batas teks.
def prompt_segments(state, question, options):
    prompt = make_prompt(state, question, options)
    start = len("Read the passage and choose one answer.\nPassage:\n")
    spans = [(start, start + len(state))]
    start = spans[-1][1] + len("\n\nQuestion:\n")
    spans.append((start, start + len(question)))
    start = spans[-1][1] + len("\nOptions:\n")
    for answer in options:
        spans.append((start + 3, start + 3 + len(answer)))
        start += 3 + len(answer) + 1
    return prompt, spans


# Memastikan tiap huruf pilihan merupakan satu token agar skornya dapat dibaca langsung.
def get_label_ids(tokenizer):
    label_ids = []
    for letter in LETTERS:
        ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError("choice label must be one token: " + letter)
        label_ids.append(ids[0])
    if len(set(label_ids)) != len(label_ids):
        raise ValueError("choice labels must use distinct token IDs")
    return label_ids


# Menggabungkan contoh menjadi batch prompt tanpa membuang teks atau pilihan jawaban.
def tokenize_choices(
    tokenizer, states, questions, options, *, max_length=512, device="cpu"
):
    if type(max_length) is not int or max_length < 2:
        raise ValueError("max_length must be an integer >= 2")
    if not isinstance(states, list) or not states:
        raise ValueError("states must be a nonempty list")
    if not isinstance(questions, list) or not isinstance(options, list):
        raise ValueError("questions and options must be lists")
    if len(states) != len(questions) or len(states) != len(options):
        raise ValueError("batch list lengths must match")
    if tokenizer.pad_token_id is None:
        raise ValueError("tokenizer requires a pad token")
    label_ids = get_label_ids(tokenizer)
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("a fast tokenizer with character offsets is required")
    prompts, spans = [], []
    for state, question, answers in zip(states, questions, options):
        prompt, boundaries = prompt_segments(state, question, answers)
        prompts.append(prompt)
        spans.append(boundaries)
    encoded = tokenizer(
        prompts,
        padding=True,
        truncation=False,
        add_special_tokens=False,
        return_tensors="pt",
        return_offsets_mapping=True,
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"].bool()
    if input_ids.shape[1] > max_length:
        raise ValueError("joint prompt exceeds max_length; no text was truncated")
    offsets = encoded["offset_mapping"]
    segment_ids = torch.zeros_like(input_ids)
    for row, boundaries in enumerate(spans):
        for number, (start, end) in enumerate(boundaries, 1):
            selected = (
                (offsets[row, :, 0] < end)
                & (offsets[row, :, 1] > start)
                & (offsets[row, :, 1] > offsets[row, :, 0])
            )
            if (segment_ids[row, selected] != 0).any():
                raise ValueError("one token overlaps multiple text segments")
            segment_ids[row, selected] = number
    segment_ids.masked_fill_(~attention_mask, 0)
    if not (segment_ids > 0).any(-1).all():
        raise ValueError("no content tokens were found")
    answer_count = max(len(answers) for answers in options)
    candidate_mask = torch.zeros(len(states), answer_count, dtype=torch.bool)
    for index, answers in enumerate(options):
        candidate_mask[index, : len(answers)] = True
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "segment_ids": segment_ids.to(device),
        "candidate_mask": candidate_mask.to(device),
        "label_ids": torch.tensor(
            label_ids[:answer_count], dtype=torch.long, device=device
        ),
    }
