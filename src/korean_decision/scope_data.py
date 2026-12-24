"""Strict conversion of reviewed character spans to token supervision."""

import torch


# Mengubah anotasi karakter lengkap menjadi target token tanpa menebak negasi dari kata kunci.
def make_scope_targets(text, offsets, text_mask, cues, predicates, scopes):
    if not isinstance(text, str) or not text:
        raise ValueError("text must be nonempty")
    if not isinstance(text_mask, torch.Tensor) or text_mask.dtype != torch.bool or text_mask.ndim != 1:
        raise TypeError("text_mask must be rank-1 bool")
    if len(offsets) != text_mask.numel() or not text_mask.any().item():
        raise ValueError("offsets must match nonempty text_mask")
    if len(cues) != len(scopes):
        raise ValueError("each annotated cue needs a complete scope list")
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
            if text_mask[index].item() and left < end and right > start:
                if left < start or right > end:
                    raise ValueError("annotation boundary cuts through a token")
                indices.append(index)
        if not indices:
            raise ValueError("annotation has no valid evidence tokens")
        return indices

    size = len(offsets)
    cue_targets = torch.full((size,), -100, dtype=torch.long, device=text_mask.device)
    predicate_targets = cue_targets.clone()
    scope_targets = torch.full((size, size), -100, dtype=torch.long, device=text_mask.device)
    cue_targets[text_mask] = 0
    predicate_targets[text_mask] = 0
    seen = set()
    for span, scope_spans in zip(cues, scopes):
        cue_indices = token_indices(span)
        if seen.intersection(cue_indices):
            raise ValueError("overlapping cue annotations are not supported")
        seen.update(cue_indices)
        cue_targets[cue_indices] = 1
        # Hanya baris cue yang lengkap diberi target; baris lain tetap tidak dianotasi.
        for index in cue_indices:
            scope_targets[index, text_mask] = 0
            for scope_span in scope_spans:
                scope_targets[index, token_indices(scope_span)] = 1
    for span in predicates:
        predicate_targets[token_indices(span)] = 1
    return {"cue_targets": cue_targets, "predicate_targets": predicate_targets,
            "scope_targets": scope_targets}
