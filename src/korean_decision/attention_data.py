"""Strict conversion of reviewed character spans to token supervision."""

import torch


# Mengubah anotasi karakter lengkap menjadi target token tanpa menebak negasi dari kata kunci.
def make_token_targets(text, offsets, text_mask, negation_spans, predicate_spans, scope_spans):
    if not isinstance(text, str) or not text:
        raise ValueError("text must be nonempty")
    if not isinstance(text_mask, torch.Tensor) or text_mask.dtype != torch.bool or text_mask.ndim != 1:
        raise TypeError("text_mask must be rank-1 bool")
    if len(offsets) != text_mask.numel() or not text_mask.any().item():
        raise ValueError("offsets must match nonempty text_mask")
    if len(negation_spans) != len(scope_spans):
        raise ValueError("each annotated negation needs a complete scope list")
    for index, offset in enumerate(offsets):
        if len(offset) != 2 or any(type(value) is not int for value in offset):
            raise ValueError("offsets must contain integer pairs")
        start, end = offset
        if not 0 <= start <= end <= len(text):
            raise ValueError("token offset outside original text")
        if text_mask[index].item() and start == end:
            raise ValueError("special or empty tokens cannot be evidence")

    # Menolak batas anotasi yang memotong token agar label tidak salah disejajarkan.
    def token_indices(span):
        if len(span) != 2 or any(type(value) is not int for value in span):
            raise ValueError("annotation spans must contain integer pairs")
        start, end = span
        if not 0 <= start < end <= len(text):
            raise ValueError("annotation span outside text")
        indices = []
        for index, (left, right) in enumerate(offsets):
            # Token BPE dapat membawa spasi di depan; spasi itu bukan bagian isi token.
            left += len(text[left:right]) - len(text[left:right].lstrip())
            if text_mask[index].item() and left < min(end, right) and right > start:
                if left < start or right > end:
                    raise ValueError("annotation boundary cuts through a token")
                indices.append(index)
        if not indices:
            raise ValueError("annotation has no valid evidence tokens")
        return indices

    size = len(offsets)
    negation_targets = torch.full((size,), -100, dtype=torch.long, device=text_mask.device)
    predicate_targets = negation_targets.clone()
    attention_targets = torch.full((size, size), -100, dtype=torch.long, device=text_mask.device)
    negation_targets[text_mask] = 0
    predicate_targets[text_mask] = 0
    seen = set()
    for span, affected_spans in zip(negation_spans, scope_spans):
        negation_indices = token_indices(span)
        if seen.intersection(negation_indices):
            raise ValueError("overlapping negation annotations are not supported")
        seen.update(negation_indices)
        negation_targets[negation_indices] = 1
        # Hanya baris token negasi yang lengkap diberi target; baris lain tetap tidak dianotasi.
        for index in negation_indices:
            attention_targets[index, text_mask] = 0
            for scope_span in affected_spans:
                attention_targets[index, token_indices(scope_span)] = 1
    for span in predicate_spans:
        predicate_targets[token_indices(span)] = 1
    return {"negation_targets": negation_targets, "predicate_targets": predicate_targets,
            "attention_targets": attention_targets}
