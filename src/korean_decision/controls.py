"""Parameter-matched residual MLP required by the main comparison."""

import math
import torch
from torch import nn
from .validation import floating, shape, finite


class MatchedMLP(nn.Module):
    # Memilih lebar MLP yang paling dekat dengan anggaran update agar perbandingan adil.
    def __init__(self, config, target_parameters):
        super().__init__()
        if type(target_parameters) is not int or target_parameters <= 0:
            raise ValueError("target parameter count must be a positive integer")
        self.config = config
        hidden_size = config.hidden_size
        fixed_parameters = 3 * hidden_size
        parameters_per_width = 2 * hidden_size + 1
        target_width = (target_parameters - fixed_parameters) / parameters_per_width
        widths = {max(1, math.floor(target_width)), max(1, math.ceil(target_width))}

        # Menghitung selisih jumlah parameter dan memilih lebar lebih kecil jika seri.
        def width_error(width):
            difference = abs(
                fixed_parameters + parameters_per_width * width - target_parameters
            )
            return difference, width

        self.width = min(widths, key=width_error)
        self.block = nn.Sequential(
            nn.Linear(hidden_size, self.width),
            nn.GELU(),
            nn.Linear(self.width, hidden_size),
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.target_parameters = target_parameters

    # Memberi update residual biasa pada fitur yang sama dengan model utama.
    def forward(self, features, mask):
        floating(features, "MLP features", self.config.check_finite)
        if features.ndim != 3:
            raise ValueError("MLP features must have rank three")
        shape(features, (*features.shape[:2], self.config.hidden_size), "MLP features")
        shape(mask, features.shape[:2], "MLP mask")
        if (
            mask.dtype != torch.bool
            or mask.device != features.device
            or not mask.any(-1).all().item()
        ):
            raise ValueError("MLP requires nonempty bool masks on the input device")
        result = self.norm(features + self.block(features)).masked_fill(
            ~mask[..., None], 0
        )
        finite(result, "MLP output", self.config.check_finite)
        return result
