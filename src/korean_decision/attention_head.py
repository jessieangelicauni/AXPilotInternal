"""Experimental FFN and Sigmoid Attention Classifier and controls on identical token features."""

from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .validation import finite, shape


@dataclass(frozen=True)
class AttentionConfig:
    hidden_size: int = 1024
    num_classes: int = 3
    ffn_size: int = 32

    # Menolak ukuran layer yang tidak valid sebelum model dibuat.
    def __post_init__(self):
        for name in ("hidden_size", "num_classes", "ffn_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least two")


@dataclass
class AttentionOutput:
    logits: torch.Tensor
    probabilities: torch.Tensor
    pooling_weights: torch.Tensor
    text_mask: torch.Tensor
    negation_logits: torch.Tensor | None = None
    predicate_logits: torch.Tensor | None = None
    attention_logits: torch.Tensor | None = None
    attention_weights: torch.Tensor | None = None
    token_features: torch.Tensor | None = None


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


# Menghitung jumlah parameter head sigmoid attention untuk menentukan anggaran pembanding MLP.
def attention_parameter_count(config):
    d, r, c = config.hidden_size, config.ffn_size, config.num_classes
    return 5 * d + 2 * d * r + r + 4 * r * r + d * c + c + 3


class AttentionHead(nn.Module):
    # Menyiapkan prediksi negasi, predikat, hubungan token, dan classifier yang kecil.
    def __init__(self, config, variant="sigmoid_attention", attention_mode="learned"):
        super().__init__()
        if not isinstance(config, AttentionConfig):
            raise TypeError("AttentionConfig required")
        if variant not in ("linear", "mlp", "attention_pooling", "auxiliary", "sigmoid_attention"):
            raise ValueError("unknown head variant")
        if attention_mode not in ("learned", "uniform", "shifted"):
            raise ValueError("unknown attention mode")
        if variant != "sigmoid_attention" and attention_mode != "learned":
            raise ValueError("attention ablations require the sigmoid_attention variant")
        self.config = config
        self.variant = variant
        self.attention_mode = attention_mode
        d, r, c = config.hidden_size, config.ffn_size, config.num_classes
        self.ffn_norm = nn.LayerNorm(d) if variant in ("sigmoid_attention", "auxiliary") else nn.Identity()
        self.pool_score = nn.Linear(d, 1) if variant in ("attention_pooling", "auxiliary", "sigmoid_attention") else None
        self.classifier = nn.Linear(d, c)
        self.mlp = None
        if variant == "mlp":
            # Lebar MLP dipilih mendekati total parameter head sigmoid attention, tanpa parameter kosong.
            width = max(1, round((attention_parameter_count(config) - c) / (d + c + 1)))
            self.mlp = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Linear(width, c))
            self.classifier = nn.Identity()
        if variant in ("sigmoid_attention", "auxiliary"):
            self.ffn_in = nn.Linear(d, r)
            self.negation_classifier = nn.Linear(d, 1)
            self.predicate_classifier = nn.Linear(d, 1)
            self.query = nn.Linear(r, r, bias=False)
            self.key = nn.Linear(r, r, bias=False)
            # Proyeksi token dipakai classifier dan loss anotasi pada kedua varian.
            self.ffn_out = nn.Linear(r, d, bias=False)
            if variant == "sigmoid_attention":
                self.value = nn.Linear(r, r, bias=False)
                self.residual_projection = nn.Linear(r, r, bias=False)

    # Mengubah hubungan sebagai ablasi tanpa memakai label atau anotasi jawaban.
    def apply_attention_ablation(self, weights, mask):
        if self.attention_mode == "learned":
            return weights
        if self.attention_mode == "uniform":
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
        negation_logits = predicate_logits = attention_logits = weights = None
        if self.variant in ("sigmoid_attention", "auxiliary"):
            ffn_features = F.gelu(self.ffn_in(self.ffn_norm(hidden)))
            hidden = hidden + self.ffn_out(ffn_features)
            negation_logits = self.negation_classifier(hidden).squeeze(-1).masked_fill(~text_mask, 0)
            predicate_logits = self.predicate_classifier(hidden).squeeze(-1).masked_fill(~text_mask, 0)
            attention_logits = self.query(ffn_features) @ self.key(ffn_features).transpose(1, 2)
            attention_logits = attention_logits / math.sqrt(self.config.ffn_size)
            pair_mask = text_mask[:, :, None] & text_mask[:, None, :]
            attention_logits = attention_logits.masked_fill(~pair_mask, 0)
            weights = attention_logits.sigmoid().masked_fill(~pair_mask, 0)
            if self.variant == "sigmoid_attention":
                weights = self.apply_attention_ablation(weights, text_mask)
                negation_attention_weights = weights * negation_logits.sigmoid()[:, :, None]
                attention_output = negation_attention_weights.transpose(1, 2) @ self.value(ffn_features)
                # Penyebut +1 membatasi update saat banyak token diprediksi sebagai negasi.
                attention_output = attention_output / (1 + negation_attention_weights.sum(1)[..., None])
                residual_update = self.ffn_out(F.gelu(self.residual_projection(ffn_features)) * attention_output)
                hidden = hidden + predicate_logits.sigmoid()[..., None] * residual_update
        hidden = hidden.masked_fill(~text_mask[..., None], 0)
        if self.pool_score is None:
            pooling_weights = text_mask.to(hidden.dtype) / text_mask.sum(-1, keepdim=True)
        else:
            scores = self.pool_score(hidden).squeeze(-1).float()
            scores = scores.masked_fill(~text_mask, torch.finfo(torch.float32).min)
            pooling_weights = scores.softmax(-1).masked_fill(~text_mask, 0)
        summary = (hidden * pooling_weights[..., None]).sum(1)
        logits = self.mlp(summary) if self.mlp is not None else self.classifier(summary)
        shape(logits, (features.shape[0], self.config.num_classes), "classification logits")
        for name, value in (
            ("decision logits", logits), ("token features", hidden),
            ("negation logits", negation_logits), ("predicate logits", predicate_logits),
            ("attention logits", attention_logits), ("attention weights", weights),
        ):
            if value is not None:
                finite(value, name)
        probabilities = logits.float().softmax(-1)
        finite(probabilities, "decision probabilities")
        return AttentionOutput(logits, probabilities, pooling_weights, text_mask.clone(), negation_logits,
                           predicate_logits, attention_logits, weights, hidden)
