"""Shared categorical output and loss for the Qwen study."""

from dataclasses import dataclass
import torch
from torch.nn import functional as loss_functions
from .validation import shape, finite


@dataclass
class DecisionOutput:
    logits: torch.Tensor
    probabilities: torch.Tensor
    candidate_mask: torch.Tensor
    decision_indices: torch.Tensor
    diagnostics: dict[str, torch.Tensor] | None


# Menghitung cross-entropy dari skor mentah dan menolak label pada pilihan kosong.
def decision_loss(output, targets):
    """Hard-target CE on raw scores. Temperature is inference-only calibration."""
    if not isinstance(targets, torch.Tensor) or targets.dtype != torch.long:
        raise TypeError("targets must be torch.long")
    batch_size, answer_count = output.logits.shape
    shape(targets, (batch_size,), "targets")
    if (
        targets.device != output.logits.device
        or ((targets < 0) | (targets >= answer_count)).any().item()
    ):
        raise ValueError("targets must be in range and share the logits device")
    if not output.candidate_mask.gather(1, targets[:, None]).all().item():
        raise ValueError("target cannot identify a missing candidate")
    finite(output.logits, "loss logits")
    logits = output.logits.float().masked_fill(
        ~output.candidate_mask, torch.finfo(torch.float32).min
    )
    loss = loss_functions.cross_entropy(logits, targets)
    finite(loss, "decision loss")
    return loss
