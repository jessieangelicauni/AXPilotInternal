"""Classification and optional human-annotated token and attention supervision."""

import math
import torch
from torch.nn import functional as F
from .validation import finite, shape


# Menghitung BCE hanya pada anotasi 0/1; -100 berarti belum dianotasi.
def annotation_loss(logits, targets, valid, name):
    if logits is None:
        raise ValueError(f"{name} requires a sigmoid attention or auxiliary head")
    if not isinstance(targets, torch.Tensor) or targets.dtype != torch.long:
        raise TypeError(f"{name} targets must be torch.long")
    shape(targets, logits.shape, name)
    if targets.device != logits.device:
        raise ValueError(f"{name} targets must share the logits device")
    if not ((targets == -100) | (targets == 0) | (targets == 1)).all().item():
        raise ValueError(f"{name} targets must be -100, 0, or 1")
    used = targets != -100
    if (used & ~valid).any().item():
        raise ValueError(f"{name} cannot annotate masked text")
    finite(logits, name)
    if not used.any().item():
        return logits.sum() * 0
    return F.binary_cross_entropy_with_logits(logits[used].float(), targets[used].float())


# Menggabungkan loss label dan anotasi; anotasi tidak pernah menjadi input forward.
def classification_loss(output, labels, text_mask, *, negation_targets=None,
               predicate_targets=None, attention_targets=None, annotation_weight=1.0):
    if isinstance(annotation_weight, bool) or not isinstance(annotation_weight, (int, float)):
        raise TypeError("annotation_weight must be a number")
    if not math.isfinite(annotation_weight) or annotation_weight < 0:
        raise ValueError("annotation_weight must be finite and nonnegative")
    if not isinstance(labels, torch.Tensor) or labels.dtype != torch.long:
        raise TypeError("labels must be torch.long")
    batch, classes = output.logits.shape
    shape(labels, (batch,), "labels")
    if labels.device != output.logits.device or not ((labels >= 0) & (labels < classes)).all().item():
        raise ValueError("labels outside class range or on wrong device")
    if not isinstance(text_mask, torch.Tensor) or text_mask.dtype != torch.bool:
        raise TypeError("text_mask must be bool")
    shape(text_mask, output.pooling_weights.shape, "loss text mask")
    if text_mask.device != output.logits.device or not text_mask.any(-1).all().item():
        raise ValueError("loss mask must have valid tokens on the logits device")
    if not torch.equal(text_mask, output.text_mask):
        raise ValueError("loss text mask differs from forward mask")
    finite(output.logits, "loss logits")
    losses = {"decision": F.cross_entropy(output.logits.float(), labels)}
    for name, logits, targets, valid in (
        ("negation", output.negation_logits, negation_targets, text_mask),
        ("predicate", output.predicate_logits, predicate_targets, text_mask),
        ("attention", output.attention_logits, attention_targets, text_mask[:, :, None] & text_mask[:, None, :]),
    ):
        if targets is not None:
            losses[name] = annotation_loss(logits, targets, valid, name)
    total = losses["decision"]
    for name, value in losses.items():
        if name != "decision":
            total = total + annotation_weight * value
    finite(total, "total loss")
    return total, losses
