import pytest
import torch
from korean_decision import ModelConfig
from korean_decision.controls import SimpleAdapter, LoReFTControl
from korean_decision.feature_update import GatedAdapter
from test_qwen import small_model


# Memastikan pembanding arah memakai bobot awal dan jumlah parameter yang sama.
def test_past_future_match():
    torch.manual_seed(81)
    future = small_model("future")
    torch.manual_seed(81)
    past = small_model("past")
    for key, value in future.feature_update.state_dict().items():
        torch.testing.assert_close(
            value, past.feature_update.state_dict()[key], rtol=0, atol=0
        )
    assert not any(
        isinstance(module, torch.nn.LayerNorm)
        for module in future.feature_update.modules()
    )


# Memeriksa anggaran parameter semua kontrol pada dimensi Qwen resmi.
def test_budget_counts():
    config = ModelConfig()
    modules = dict(
        future=GatedAdapter(config, 8, "future"),
        past=GatedAdapter(config, 8, "past"),
        local=GatedAdapter(config, 8, "local"),
        adapter=SimpleAdapter(config, 16),
        loreft=LoReFTControl(config, 16),
    )
    counts = {
        name: sum(value.numel() for value in module.parameters())
        for name, module in modules.items()
    }
    assert counts == dict(
        future=32785, past=32785, local=32777, adapter=32768, loreft=32784
    )


# Memeriksa formula LoReFT, ortogonalitas basis, dan gradien yang valid.
def test_loreft_formula():
    config = ModelConfig(
        vocab_size=64, hidden_size=8, num_heads=2, intermediate_size=16, pad_token_id=0
    )
    model = LoReFTControl(config, 4)
    x, tokens = torch.randn(2, 1, 8), torch.randn(2, 3, 8)
    mask, segments = torch.ones(2, 3, dtype=torch.bool), torch.ones(
        2, 3, dtype=torch.long
    )
    basis = model.basis()
    torch.testing.assert_close(basis.T @ basis, torch.eye(4), atol=1e-6, rtol=1e-5)
    expected = x + (model.source(x) - x @ basis) @ basis.T
    result = model(x, tokens, mask, segments)
    torch.testing.assert_close(result.features, expected)
    torch.testing.assert_close(result.features, x, atol=1e-6, rtol=1e-5)
    result.features.square().sum().backward()
    assert all(
        value.grad is not None and torch.isfinite(value.grad).all()
        for value in model.parameters()
    )
