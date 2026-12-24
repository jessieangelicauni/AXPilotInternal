"""One frozen-backbone call followed by an experimental decision head."""

import torch
from torch import nn
from .attention_head import AttentionConfig, AttentionHead
from .validation import shape


class AttentionDecisionModel(nn.Module):
    # Membekukan backbone agar perbandingan head tidak bercampur dengan perubahan LoRA.
    def __init__(self, encoder, config, variant="sigmoid_attention", attention_mode="learned"):
        super().__init__()
        if not isinstance(encoder, nn.Module):
            raise TypeError("encoder must be a PyTorch module")
        if not isinstance(config, AttentionConfig):
            raise TypeError("AttentionConfig required")
        if any("LoRALinear" == type(layer).__name__ for layer in encoder.modules()):
            raise ValueError("use a clean shared backbone without LoRA")
        self.encoder = encoder.requires_grad_(False)
        self.encoder.eval()
        self.head = AttentionHead(config, variant, attention_mode)

    # Menjaga dropout backbone tetap mati saat head masuk mode training.
    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    # Membaca prompt sekali; text_mask menunjuk teks bukti tanpa padding atau label opsi.
    def forward(self, input_ids, attention_mask, text_mask):
        if not isinstance(input_ids, torch.Tensor) or input_ids.dtype != torch.long or input_ids.ndim != 2:
            raise TypeError("input_ids must be rank-2 torch.long")
        if not isinstance(attention_mask, torch.Tensor) or attention_mask.dtype != torch.bool:
            raise TypeError("attention_mask must be bool")
        if not isinstance(text_mask, torch.Tensor) or text_mask.dtype != torch.bool:
            raise TypeError("text_mask must be bool")
        shape(attention_mask, input_ids.shape, "attention mask")
        shape(text_mask, input_ids.shape, "text mask")
        if input_ids.device != attention_mask.device or input_ids.device != text_mask.device:
            raise ValueError("all model inputs must share a device")
        if (text_mask & ~attention_mask).any().item() or not text_mask.any(-1).all().item():
            raise ValueError("text_mask must select nonempty valid evidence")
        self.encoder.eval()
        with torch.no_grad():
            features = self.encoder(input_ids, attention_mask)
        return self.head(features, text_mask)
