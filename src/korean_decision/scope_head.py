"""Experimental negation-scope head and controls on identical token features."""

from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .validation import finite, shape


@dataclass(frozen=True)
class ScopeConfig:
    hidden_size: int = 1024
    num_classes: int = 3
    relation_size: int = 32

    # Menolak ukuran layer yang tidak valid sebelum model dibuat.
    def __post_init__(self):
        for name in ("hidden_size", "num_classes", "relation_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least two")


@dataclass
class ScopeOutput:
    logits: torch.Tensor
    probabilities: torch.Tensor
    token_weights: torch.Tensor
    text_mask: torch.Tensor
    cue_logits: torch.Tensor | None = None
    predicate_logits: torch.Tensor | None = None
    scope_logits: torch.Tensor | None = None
    relation_weights: torch.Tensor | None = None
    updated_features: torch.Tensor | None = None


# Memeriksa fitur dan mask; hanya token teks yang boleh memengaruhi keputusan.
def check_features(features, text_mask, hidden_size):
    if not isinstance(features, torch.Tensor) or not features.is_floating_point():
        raise TypeError("features must be a floating-point tensor")
    if features.ndim != 3 or min(features.shape) < 1:
        raise ValueError("features must have nonempty shape [batch, tokens, hidden]")
    shape(features, (*features.shape[:2], hidden_size), "features")
    if not isinstance(text_mask, torch.Tensor) or text_mask.dtype != torch.bool:
        raise TypeError("text_mask must be bool")
    shape(text_mask, features.shape[:2], "text_mask")
    if text_mask.device != features.device or not text_mask.any(-1).all().item():
        raise ValueError("each example needs text tokens on the features device")
    finite(features, "features")


# Menghitung jumlah parameter head scope untuk menentukan anggaran pembanding MLP.
def scope_parameter_count(config):
    d, r, c = config.hidden_size, config.relation_size, config.num_classes
    return 5 * d + 2 * d * r + r + 4 * r * r + d * c + c + 3


class ScopeHead(nn.Module):
    # Menyiapkan prediksi negasi, predikat, hubungan token, dan classifier yang kecil.
    def __init__(self, config, variant="scope", binding_mode="learned"):
        super().__init__()
        if not isinstance(config, ScopeConfig):
            raise TypeError("ScopeConfig required")
        if variant not in ("linear", "mlp", "attention", "auxiliary", "scope"):
            raise ValueError("unknown head variant")
        if binding_mode not in ("learned", "uniform", "shuffled"):
            raise ValueError("unknown binding mode")
        if variant != "scope" and binding_mode != "learned":
            raise ValueError("binding ablations require the scope variant")
        self.config = config
        self.variant = variant
        self.binding_mode = binding_mode
        d, r, c = config.hidden_size, config.relation_size, config.num_classes
        self.norm = nn.LayerNorm(d) if variant in ("scope", "auxiliary") else nn.Identity()
        self.pool = nn.Linear(d, 1) if variant in ("attention", "auxiliary", "scope") else None
        self.classifier = nn.Linear(d, c)
        self.mlp = None
        if variant == "mlp":
            # Lebar MLP dipilih mendekati total parameter head scope, tanpa parameter kosong.
            width = max(1, round((scope_parameter_count(config) - c) / (d + c + 1)))
            self.mlp = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Linear(width, c))
            self.classifier = nn.Identity()
        if variant in ("scope", "auxiliary"):
            self.down = nn.Linear(d, r)
            self.cue = nn.Linear(d, 1)
            self.predicate = nn.Linear(d, 1)
            self.query = nn.Linear(r, r, bias=False)
            self.key = nn.Linear(r, r, bias=False)
            # Proyeksi token dipakai classifier dan loss anotasi pada kedua varian.
            self.up = nn.Linear(r, d, bias=False)
            if variant == "scope":
                self.operator = nn.Linear(r, r, bias=False)
                self.target = nn.Linear(r, r, bias=False)

    # Mengubah hubungan sebagai ablasi tanpa memakai label atau anotasi jawaban.
    def change_relations(self, weights, mask):
        if self.binding_mode == "learned":
            return weights
        if self.binding_mode == "uniform":
            pair_mask = mask[:, :, None] & mask[:, None, :]
            # Menyamakan total bobot tiap sumber agar ablasi tidak sekadar mengubah besar pesan.
            mean = weights.sum(-1, keepdim=True) / mask.sum(-1)[:, None, None]
            return mean * pair_mask.to(weights.dtype)
        changed = torch.zeros_like(weights)
        for row in range(mask.shape[0]):
            indices = mask[row].nonzero(as_tuple=True)[0]
            # Menggeser tujuan satu posisi hanya di antara token teks yang valid.
            changed[row, :, indices] = weights[row, :, indices.roll(1)]
        return changed

    # Mengikat negasi ke token yang dipengaruhi dan menghitung keputusan tanpa generate().
    def forward(self, features, text_mask):
        check_features(features, text_mask, self.config.hidden_size)
        # Head memakai FP32 secara default, termasuk ketika backbone menghasilkan BF16.
        dtype = next(self.parameters()).dtype
        hidden = features.to(dtype=dtype).masked_fill(~text_mask[..., None], 0)
        cue_logits = predicate_logits = scope_logits = weights = None
        if self.variant in ("scope", "auxiliary"):
            small = F.gelu(self.down(self.norm(hidden)))
            hidden = hidden + self.up(small)
            cue_logits = self.cue(hidden).squeeze(-1).masked_fill(~text_mask, 0)
            predicate_logits = self.predicate(hidden).squeeze(-1).masked_fill(~text_mask, 0)
            scope_logits = self.query(small) @ self.key(small).transpose(1, 2)
            scope_logits = scope_logits / math.sqrt(self.config.relation_size)
            pair_mask = text_mask[:, :, None] & text_mask[:, None, :]
            scope_logits = scope_logits.masked_fill(~pair_mask, 0)
            weights = scope_logits.sigmoid().masked_fill(~pair_mask, 0)
            if self.variant == "scope":
                weights = self.change_relations(weights, text_mask)
                active = weights * cue_logits.sigmoid()[:, :, None]
                message = active.transpose(1, 2) @ self.operator(small)
                # Penyebut +1 membatasi update saat banyak token diprediksi sebagai negasi.
                message = message / (1 + active.sum(1)[..., None])
                change = self.up(F.gelu(self.target(small)) * message)
                hidden = hidden + predicate_logits.sigmoid()[..., None] * change
        hidden = hidden.masked_fill(~text_mask[..., None], 0)
        if self.pool is None:
            token_weights = text_mask.to(hidden.dtype) / text_mask.sum(-1, keepdim=True)
        else:
            scores = self.pool(hidden).squeeze(-1).float()
            scores = scores.masked_fill(~text_mask, torch.finfo(torch.float32).min)
            token_weights = scores.softmax(-1).masked_fill(~text_mask, 0)
        summary = (hidden * token_weights[..., None]).sum(1)
        logits = self.mlp(summary) if self.mlp is not None else self.classifier(summary)
        shape(logits, (features.shape[0], self.config.num_classes), "scope logits")
        for name, value in (
            ("decision logits", logits), ("updated features", hidden),
            ("cue logits", cue_logits), ("predicate logits", predicate_logits),
            ("scope logits", scope_logits), ("relations", weights),
        ):
            if value is not None:
                finite(value, name)
        probabilities = logits.float().softmax(-1)
        finite(probabilities, "decision probabilities")
        return ScopeOutput(logits, probabilities, token_weights, text_mask.clone(), cue_logits,
                           predicate_logits, scope_logits, weights, hidden)
