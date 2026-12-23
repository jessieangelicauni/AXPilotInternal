"""Segment-bounded context gates and zero-initialized residual adapters."""

from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as functions
from .validation import finite, floating, shape


@dataclass
class FeatureUpdateOutput:
    features: torch.Tensor
    token_weights: torch.Tensor
    token_gate_values: torch.Tensor
    feature_gate_values: torch.Tensor


# Memeriksa fitur, mask, dan penanda bagian teks sebelum konteks dihitung.
def validate_inputs(features, tokens, mask, segments, config):
    floating(features, "decision features", config.check_finite)
    floating(tokens, "token features", config.check_finite)
    if tokens.ndim != 3:
        raise ValueError("token features must have rank three")
    batch, length, size = tokens.shape
    shape(tokens, (batch, length, config.hidden_size), "token features")
    shape(features, (batch, 1, size), "decision features")
    shape(mask, (batch, length), "attention mask")
    shape(segments, (batch, length), "text segments")
    if mask.dtype != torch.bool or segments.dtype != torch.long:
        raise TypeError("mask must be bool and segments must be long")
    if any(item.device != tokens.device for item in [features, mask, segments]):
        raise ValueError("all inputs must share a device")
    if (segments < 0).any() or ((segments > 0) & ~mask).any():
        raise ValueError("invalid text segments or content on padding")
    if not (segments > 0).any(-1).all():
        raise ValueError("each prompt needs content tokens")


# Mengambil rata-rata token sebelum atau sesudah posisi saat ini dalam bagian teks yang sama.
def context_mean(values, segments, direction):
    if direction not in ("past", "future"):
        raise ValueError("context direction must be past or future")
    floating(values, "context features")
    if values.ndim != 3 or segments.shape != values.shape[:2]:
        raise ValueError("invalid context shapes")
    if (
        segments.dtype != torch.long
        or segments.device != values.device
        or (segments < 0).any()
    ):
        raise ValueError("invalid context segments")
    batch, length, size = values.shape
    if length < 1:
        raise ValueError("context cannot be empty")
    valid = segments > 0
    masked = values * valid.unsqueeze(-1)
    sums = functions.pad(masked.cumsum(1), (0, 0, 1, 0))
    counts = functions.pad(valid.long().cumsum(1), (1, 0))
    positions = torch.arange(length, device=values.device).expand(batch, -1)
    if direction == "past":
        changed = functions.pad(segments[:, 1:] != segments[:, :-1], (1, 0), value=True)
        bounds = torch.where(changed, positions, 0).cummax(1).values
        total = sums[:, :-1] - sums.gather(1, bounds.unsqueeze(-1).expand(-1, -1, size))
        count = counts[:, :-1] - counts.gather(1, bounds)
    else:
        changed = functions.pad(segments[:, 1:] != segments[:, :-1], (0, 1), value=True)
        bounds = (
            torch.where(changed, positions + 1, length).flip(1).cummin(1).values.flip(1)
        )
        total = sums.gather(1, bounds.unsqueeze(-1).expand(-1, -1, size)) - sums[:, 1:]
        count = counts.gather(1, bounds) - counts[:, 1:]
    result = total / count.clamp_min(1).unsqueeze(-1)
    return result.masked_fill(~valid.unsqueeze(-1), 0)


class ContextGate(nn.Module):
    # Memakai proyeksi kecil agar pembaca token tidak membutuhkan matriks hidden-size penuh.
    def __init__(self, config, rank, mode):
        super().__init__()
        if type(rank) is not int or not 1 <= rank <= config.hidden_size // 2:
            raise ValueError("head rank must be between one and half the hidden size")
        if mode not in ("local", "past", "future"):
            raise ValueError("unknown gate context")
        self.config, self.rank, self.mode = config, rank, mode
        self.query = nn.Linear(config.hidden_size, rank, bias=False)
        self.key = nn.Linear(config.hidden_size, rank, bias=False)
        self.token_gate = nn.Linear(rank if mode == "local" else 2 * rank, 1)

    # Membandingkan keputusan dengan token, lalu menilai gate menggunakan konteks yang dipilih.
    def forward(self, features, tokens, mask, segments):
        validate_inputs(features, tokens, mask, segments, self.config)
        keys = self.key(tokens)
        query = self.query(features)
        valid = segments > 0
        scores = torch.einsum("bmr,blr->bml", query, keys).float() / math.sqrt(
            self.rank
        )
        weights = torch.sigmoid(scores) * valid[:, None]
        gate_input = keys
        if self.mode != "local":
            nearby = context_mean(keys.float(), segments, self.mode).to(keys.dtype)
            gate_input = torch.cat([keys, nearby], dim=-1)
        gates = torch.sigmoid(self.token_gate(gate_input).squeeze(-1).float()) * valid
        strength = (weights * gates[:, None]).sum(-1) / weights.sum(-1).clamp_min(1e-6)
        return weights, gates, strength


class GatedAdapter(nn.Module):
    # Menyiapkan residual adapter yang mulai dari identity, tanpa aturan membalik makna.
    def __init__(self, config, rank=8, mode="future"):
        super().__init__()
        self.reader = ContextGate(config, rank, mode)
        self.down = nn.Linear(config.hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, config.hidden_size, bias=False)
        nn.init.zeros_(self.up.weight)

    # Menambahkan koreksi yang dipelajari dengan kekuatan dari gate konteks.
    def forward(self, features, tokens, mask, segments):
        weights, gates, strength = self.reader(features, tokens, mask, segments)
        change = self.up(functions.gelu(self.down(features)))
        result = features + strength.unsqueeze(-1).to(features.dtype) * change
        finite(result, "adapter features")
        return FeatureUpdateOutput(result, weights, gates, strength)
