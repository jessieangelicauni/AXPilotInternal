import pytest
import torch
from korean_decision import ModelConfig
from korean_decision.feature_update import GatedFeatureUpdate, projection_update


# Memeriksa rumus refleksi, panjang vektor, inverse, serta gradien.
def test_direction_update_reference():
    x = torch.randn(2, 1, 8, requires_grad=True)
    direction = torch.randn(8, requires_grad=True)
    unit = direction / direction.norm()
    expected = x - 2 * (x * unit).sum(-1, keepdim=True) * unit
    actual = projection_update(x, direction)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        projection_update(actual, direction), x, atol=1e-6, rtol=1e-5
    )
    torch.testing.assert_close(actual.norm(dim=-1), x.norm(dim=-1))
    actual.square().sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(direction.grad).all()


# Memeriksa fallback arah nol agar normalisasi tidak menghasilkan NaN.
def test_zero_direction():
    x = torch.randn(2, 8)
    expected = x.clone()
    expected[:, 0] *= -1
    torch.testing.assert_close(projection_update(x, torch.zeros(8)), expected)


# Memeriksa gate dan mask terhadap perhitungan langsung.
def test_gate_reference():
    config = ModelConfig(
        vocab_size=32, hidden_size=8, num_heads=2, intermediate_size=16, pad_token_id=0
    )
    module = GatedFeatureUpdate(config)
    x, tokens = torch.randn(2, 1, 8), torch.randn(2, 4, 8)
    mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
    result = module(x, tokens, mask)
    weights = (
        torch.sigmoid(
            torch.einsum("bmd,bld->bml", module.query(x), module.key(tokens)) / 8**0.5
        )
        * mask[:, None]
    )
    gates = torch.sigmoid(module.token_gate(tokens).squeeze(-1)) * mask
    strength = (weights * gates[:, None]).sum(-1) / weights.sum(-1).clamp_min(1e-6)
    expected = x + strength[..., None] * (projection_update(x, module.direction) - x)
    torch.testing.assert_close(result.features, expected)
    assert (result.token_weights.masked_select(~mask[:, None]) == 0).all()
    changed = tokens.clone()
    changed[~mask] = 100
    torch.testing.assert_close(module(x, changed, mask).features, result.features)
    with pytest.raises(ValueError):
        module(x, tokens, torch.zeros_like(mask))
    with pytest.raises(FloatingPointError):
        module(x * float("nan"), tokens, mask)
