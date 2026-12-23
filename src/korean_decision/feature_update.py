from dataclasses import dataclass
import math
import torch
from torch import nn
from .validation import shape, floating, finite


@dataclass
class FeatureUpdateOutput:
    features: torch.Tensor
    token_weights: torch.Tensor
    token_gate_values: torch.Tensor
    feature_gate_values: torch.Tensor


# Membalik komponen vektor evidence sepanjang satu arah yang dinormalkan, dengan
# penanganan aman untuk arah nol.
def projection_update(features, direction):
    """Direction-based feature update. A fixed unit vector handles a zero norm."""
    floating(features, "feature update input")
    floating(direction, "update direction")
    if (
        features.ndim < 2
        or direction.ndim != 1
        or features.shape[-1] != direction.numel()
    ):
        raise ValueError("update direction must match the final event dimension")
    if features.device != direction.device:
        raise ValueError("feature update inputs must share a device")
    # Compute normalization and feature update in FP32 for fp16/bf16 stability.
    feature_vectors = features.float()
    direction_vector = direction.float()
    direction_length = direction_vector.norm()
    fallback = torch.zeros_like(direction_vector)
    fallback[0] = 1
    unit_direction = torch.where(
        direction_length > 1e-6,
        direction_vector / direction_length.clamp_min(1e-6),
        fallback,
    )
    # Measure the part along our direction, then flip that part.
    direction_part = (feature_vectors * unit_direction).sum(-1, keepdim=True)
    change_to_remove = 2 * direction_part * unit_direction
    result = feature_vectors - change_to_remove
    finite(result, "feature update result")
    return result.to(features.dtype)


class GatedFeatureUpdate(nn.Module):
    # Menyiapkan gate dan aturan perubahan evidence yang dipilih untuk eksperimen feature_update.
    def __init__(self, config, mode="projection"):
        super().__init__()
        if mode not in ("projection", "gated_linear", "residual_mlp", "identity"):
            raise ValueError("unknown feature_update transformation")
        self.config = config
        self.mode = mode
        hidden_size = config.hidden_size
        if mode == "identity":
            return
        self.query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.key = nn.Linear(hidden_size, hidden_size, bias=False)
        self.token_gate = nn.Linear(hidden_size, 1)
        if mode == "projection":
            self.direction = nn.Parameter(
                torch.randn(hidden_size) / math.sqrt(hidden_size)
            )
        elif mode == "gated_linear":
            self.transform = nn.Linear(hidden_size, hidden_size)
        else:
            self.transform = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, hidden_size),
            )

    # Menghitung bobot token dan kekuatan perubahan tiap evidence, lalu menerapkan
    # pembaruan yang dipilih.
    def forward(self, features, token_vectors, mask):
        floating(features, "feature_update features", self.config.check_finite)
        floating(token_vectors, "feature_update input", self.config.check_finite)
        if token_vectors.ndim != 3 or features.ndim != 3:
            raise ValueError("feature_update inputs must have rank 3")
        batch_size, length, hidden_size = token_vectors.shape
        shape(
            token_vectors,
            (batch_size, length, self.config.hidden_size),
            "feature_update input",
        )
        shape(
            features,
            (batch_size, self.config.num_features, hidden_size),
            "feature_update features",
        )
        shape(mask, (batch_size, length), "feature_update mask")
        if (
            mask.dtype != torch.bool
            or mask.device != token_vectors.device
            or features.device != token_vectors.device
        ):
            raise ValueError("feature_update mask must be bool and devices must agree")
        if not mask.any(-1).all().item():
            raise ValueError("feature_update input cannot have empty rows")
        if self.mode == "identity":
            return FeatureUpdateOutput(
                features,
                token_vectors.new_zeros(batch_size, features.shape[1], length),
                token_vectors.new_zeros(batch_size, length),
                token_vectors.new_zeros(batch_size, features.shape[1]),
            )
        # First ask which passage tokens belong to each feature vector.
        feature_queries = self.query(features)
        token_keys = self.key(token_vectors)
        scores = torch.einsum("bmd,bld->bml", feature_queries, token_keys)
        scores = scores.float() / math.sqrt(hidden_size)
        token_weights = torch.sigmoid(scores) * mask[:, None, :]
        token_gate_values = (
            torch.sigmoid(self.token_gate(token_vectors).squeeze(-1).float()) * mask
        )
        total_token_weight = token_weights.sum(-1)
        weighted_gate = (token_weights * token_gate_values[:, None, :]).sum(-1)
        feature_gate_values = weighted_gate / total_token_weight.clamp_min(1e-6)
        if self.mode == "projection":
            transformed = projection_update(features, self.direction)
        elif self.mode == "gated_linear":
            transformed = self.transform(features)
        else:
            transformed = features + self.transform(features)
        update_strengths = feature_gate_values.unsqueeze(-1).to(features.dtype)
        # A small strength keeps the old evidence; a large one changes it more.
        proposed_change = transformed - features
        output = features + update_strengths * proposed_change
        shape(output, features.shape, "updated features")
        finite(output, "updated features", self.config.check_finite)
        finite(feature_gate_values, "event token_gate_values", self.config.check_finite)
        return FeatureUpdateOutput(
            output, token_weights, token_gate_values, feature_gate_values
        )
