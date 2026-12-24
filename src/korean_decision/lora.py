"""Small PyTorch LoRA layers; the pretrained linear weights stay frozen."""

import math
import torch
from torch import nn
from torch.nn import functional as functions


class LoRALinear(nn.Module):
    # Menambahkan dua matriks kecil pada layer linear tanpa mengubah bobot pretrained.
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("LoRA requires a linear layer")
        if type(rank) is not int or rank < 1:
            raise ValueError("LoRA rank must be a positive integer")
        if (
            isinstance(alpha, bool)
            or not isinstance(alpha, (int, float))
            or not math.isfinite(alpha)
            or alpha <= 0
        ):
            raise ValueError("LoRA alpha must be positive and finite")
        self.base = base
        self.base.requires_grad_(False)
        self.scale = alpha / rank
        self.adapter_down = nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device)
        )
        self.adapter_up = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.adapter_down, a=math.sqrt(5))

    # Menggabungkan keluaran pretrained dengan perubahan kecil dari adapter.
    def forward(self, inputs):
        base_output = self.base(inputs)
        adapter_inputs = inputs.to(self.adapter_down.dtype)
        small_values = functions.linear(adapter_inputs, self.adapter_down)
        adapter_output = functions.linear(small_values, self.adapter_up)
        return base_output + (adapter_output * self.scale).to(base_output.dtype)


# Memasang adapter pada layer bernama; bawaan Q dan V agar jumlah parameter trainable kecil.
def add_lora(backbone, rank=8, alpha=16, names=("q_proj", "v_proj")):
    if type(rank) is not int or rank < 1:
        raise ValueError("LoRA rank must be a positive integer")
    targets = []
    for module in backbone.modules():
        for name, child in module.named_children():
            if name in names and isinstance(child, nn.Linear):
                targets.append((module, name, child))
    if not targets:
        raise ValueError("No target projection layers found")
    for parent, name, layer in targets:
        setattr(parent, name, LoRALinear(layer, rank=rank, alpha=alpha))
    return len(targets)
