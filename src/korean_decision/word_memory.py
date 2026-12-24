"""Word-budget Gated DeltaNet: memory decay and write strength are set per word, not per token."""

from contextlib import contextmanager
from dataclasses import dataclass
import math
import types
import torch
from torch import nn
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

MODES = ("token", "decay", "decay_write")


# Menjumlahkan nilai token per kata lalu mengembalikannya ke setiap token kata itu.
def word_sum(values, word_ids):
    size = int(word_ids.max()) + 1
    index = word_ids[..., None].expand_as(values)
    totals = values.new_zeros(values.shape[0], size, values.shape[-1])
    return totals.scatter_add(1, index, values).gather(1, index)


# Menandai token pertama setiap kata; anggaran peluruhan dibayarkan di sana.
def word_starts(word_ids):
    starts = torch.ones_like(word_ids, dtype=torch.bool)
    starts[:, 1:] = word_ids[:, 1:] != word_ids[:, :-1]
    return starts


# Mengubah gate per token menjadi anggaran per kata yang tidak bergantung jumlah token.
def word_budget(log_decay, beta, word_ids, scale, mode):
    """Return (log_decay, beta) whose word totals do not grow with the token count.

    log_decay, beta: [batch, tokens, heads]; scale: the word size factor, same shape.
    Total log decay of a word = mean token log decay * scale, all paid at its first token.
    Total log keep, log(1 - beta), of a word = mean token log keep * scale, shared equally.
    """
    if mode not in MODES[1:]:
        raise ValueError("word budget mode must be decay or decay_write")
    counts = word_sum(torch.ones_like(log_decay), word_ids)
    decay_total = word_sum(log_decay, word_ids) / counts * scale
    new_decay = decay_total * word_starts(word_ids)[..., None]
    if mode == "decay":
        return new_decay, beta
    keep = torch.log1p(-beta.float().clamp(max=1 - 1e-6))
    keep_total = word_sum(keep, word_ids) / counts * scale
    return new_decay, -torch.expm1(keep_total / counts)


@dataclass
class WordContext:
    """Word layout of the current batch, shared by all patched layers."""

    word_ids: torch.Tensor | None = None
    units: torch.Tensor | None = None
    # Fungsi diagnostik opsional: menerima layer, log decay dan beta, lalu mengembalikan penggantinya.
    override: object = None


class WordScale(nn.Module):
    # Mengubah jumlah karakter kata menjadi skala waktu bahasa per head.
    def __init__(self, heads, exponent):
        super().__init__()
        self.log_gain = nn.Parameter(torch.zeros(heads))
        self.exponent = nn.Parameter(torch.full((heads,), float(exponent)))

    # Skala bergantung pada teks kata, sehingga pemisahan token tidak dapat mengubahnya.
    def forward(self, units):
        return torch.exp(self.log_gain + self.exponent * torch.log(units.float())[..., None])


# Menjalankan layer asli Qwen3.5 dengan gate yang sudah diubah; tanpa cache generasi.
def delta_forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
    if cache is not None:
        raise ValueError("word-budget memory reads the whole text at once; use_cache=False")
    hidden_states = qwen.apply_mask_to_padding_states(hidden_states, attention_mask)
    batch, length, _ = hidden_states.shape
    mixed = self.in_proj_qkv(hidden_states).transpose(1, 2)
    mixed = qwen.causal_conv1d_forward(
        self.conv1d, mixed, None, self.layer_idx, activation=self.activation
    ).transpose(1, 2)
    query, key, value = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    query = query.reshape(batch, length, -1, self.head_k_dim)
    key = key.reshape(batch, length, -1, self.head_k_dim)
    value = value.reshape(batch, length, -1, self.head_v_dim)
    beta = self.in_proj_b(hidden_states).sigmoid()
    gate = self.in_proj_a(hidden_states).float() + self.dt_bias
    log_decay = -self.A_log.float().exp() * nn.functional.softplus(gate)
    context = self.word_context
    if context.override is not None:
        log_decay, beta = context.override(self.layer_idx, log_decay, beta)
    elif self.word_mode != "token":
        if context.word_ids is None or context.word_ids.shape != (batch, length):
            raise ValueError("word layout is missing or does not match the input")
        scale = self.word_scale(context.units)
        log_decay, beta = word_budget(log_decay, beta, context.word_ids, scale, self.word_mode)
    output, _ = qwen.torch_chunk_gated_delta_rule(
        query, key, value, g=log_decay, beta=beta, initial_state=None,
        output_final_state=False, use_qk_l2norm_in_kernel=True,
    )
    gated = self.norm(
        output.reshape(-1, self.head_v_dim),
        self.in_proj_z(hidden_states).reshape(-1, self.head_v_dim),
    )
    return self.out_proj(gated.reshape(batch, length, -1))


# Memasang memori kata pada semua layer Gated DeltaNet tanpa mengubah bobot pretrained.
def install_word_memory(model, mode="decay_write", exponent=0.5):
    if mode not in MODES:
        raise ValueError("unknown word memory mode")
    if not math.isfinite(exponent):
        raise ValueError("exponent must be finite")
    context = WordContext()
    layers = [m for m in model.modules() if isinstance(m, qwen.Qwen3_5GatedDeltaNet)]
    if not layers:
        raise ValueError("this backbone has no Gated DeltaNet layers")
    for layer in layers:
        layer.word_context = context
        layer.word_mode = mode
        layer.word_scale = WordScale(layer.num_v_heads, exponent).to(layer.A_log.device)
        layer.forward = types.MethodType(delta_forward, layer)
    return context


# Memberi tata letak kata pada satu forward lalu membersihkannya agar batch tidak tertukar.
@contextmanager
def word_layout_for(context, word_ids=None, units=None, override=None):
    context.word_ids, context.units, context.override = word_ids, units, override
    try:
        yield context
    finally:
        context.word_ids = context.units = context.override = None
