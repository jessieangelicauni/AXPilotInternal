"""Budget controls for the context-gating experiment."""

import torch
from torch import nn
from torch.nn import functional as functions
from .feature_update import FeatureUpdateOutput, validate_inputs
from .validation import finite


# Membungkus fitur kontrol tanpa mengarang bobot token yang tidak dihitung.
def control_output(features, tokens):
    batch, length, _ = tokens.shape
    return FeatureUpdateOutput(
        features,
        tokens.new_zeros(batch, 1, length),
        tokens.new_zeros(batch, length),
        tokens.new_ones(batch, 1),
    )


class SimpleAdapter(nn.Module):
    # Memakai residual MLP dengan anggaran hampir sama tanpa pembaca konteks.
    def __init__(self, config, rank):
        super().__init__()
        self.config = config
        self.down = nn.Linear(config.hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, config.hidden_size, bias=False)
        nn.init.zeros_(self.up.weight)

    # Memberi koreksi biasa pada fitur keputusan yang sama.
    def forward(self, features, tokens, mask, segments):
        validate_inputs(features, tokens, mask, segments, self.config)
        result = features + self.up(functions.gelu(self.down(features)))
        finite(result, "plain adapter output")
        return control_output(result, tokens)


class LoReFTControl(nn.Module):
    # Menerapkan operator LoReFT dengan basis QR dan inisialisasi identity untuk protokol bersama.
    def __init__(self, config, rank):
        super().__init__()
        if type(rank) is not int or not 1 <= rank <= config.hidden_size:
            raise ValueError("invalid LoReFT rank")
        self.config = config
        self.rotation = nn.Parameter(torch.empty(config.hidden_size, rank))
        nn.init.orthogonal_(self.rotation)
        self.source = nn.Linear(config.hidden_size, rank)
        with torch.no_grad():
            self.source.weight.copy_(self.basis().T)
            self.source.bias.zero_()

    # Membuat kolom basis ortonormal tanpa menyimpan matriks hidden-size penuh.
    def basis(self):
        basis, triangular = torch.linalg.qr(self.rotation, mode="reduced")
        signs = torch.diagonal(triangular).sign()
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        return basis * signs

    # Mengoreksi representasi dengan formula sumber LoReFT, bukan mengklaim metode ini sebagai temuan baru.
    def forward(self, features, tokens, mask, segments):
        validate_inputs(features, tokens, mask, segments, self.config)
        basis = self.basis()
        change = self.source(features) - features @ basis
        result = features + change @ basis.T
        finite(result, "LoReFT control output")
        return control_output(result, tokens)


class LinearClassifier(nn.Module):
    # Menyalin readout awal Qwen menjadi classifier linear yang boleh dilatih.
    def __init__(self, config, answer_weights):
        super().__init__()
        if not isinstance(answer_weights, torch.Tensor) or answer_weights.ndim != 2:
            raise ValueError("answer weights must be a matrix")
        if (
            answer_weights.dtype != torch.float32
            or answer_weights.device.type != "cpu"
            or answer_weights.shape[1] != config.hidden_size
            or not 2 <= answer_weights.shape[0] <= 26
        ):
            raise ValueError("invalid linear classifier dimensions or dtype")
        finite(answer_weights, "initial linear weights")
        self.classifier = nn.Linear(config.hidden_size, len(answer_weights))
        with torch.no_grad():
            self.classifier.weight.copy_(answer_weights)
            self.classifier.bias.zero_()

    # Mengubah vektor terakhir menjadi skor jawaban tanpa adapter atau gate.
    def forward(self, features):
        if features.ndim != 3 or features.shape[1:] != (1, self.classifier.in_features):
            raise ValueError("linear features must have shape batch x 1 x hidden")
        logits = self.classifier(features[:, 0])
        finite(logits, "linear classifier logits")
        return logits
