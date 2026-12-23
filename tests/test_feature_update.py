import pytest
import torch
from korean_decision import ModelConfig
from korean_decision.feature_update import context_mean, GatedAdapter


# Memeriksa ringkasan konteks terhadap perhitungan satu per satu, termasuk batas bagian teks.
@pytest.mark.parametrize("direction", ["past", "future"])
def test_context_reference(direction):
    values = torch.randn(2, 9, 3, requires_grad=True)
    segments = torch.tensor([[0, 1, 1, 0, 2, 2, 2, 0, 0], [0, 1, 1, 1, 0, 2, 0, 3, 3]])
    result = context_mean(values, segments, direction)
    expected = torch.zeros_like(values)
    for row in range(2):
        for position in range(9):
            if segments[row, position] == 0:
                continue
            members = []
            step = -1 if direction == "past" else 1
            cursor = position + step
            while 0 <= cursor < 9 and segments[row, cursor] == segments[row, position]:
                members.append(cursor)
                cursor += step
            if members:
                expected[row, position] = values[row, members].mean(0)
    torch.testing.assert_close(result, expected)
    result.square().sum().backward()
    assert torch.isfinite(values.grad).all()


# Memastikan isi opsi lain tidak masuk langsung ke ringkasan segmen saat ini.
def test_segment_boundary():
    values = torch.randn(1, 6, 2)
    segments = torch.tensor([[1, 1, 0, 2, 2, 2]])
    changed = values.clone()
    changed[:, 3:] = 1000
    for direction in ["past", "future"]:
        torch.testing.assert_close(
            context_mean(values, segments, direction)[:, :2],
            context_mean(changed, segments, direction)[:, :2],
        )


# Memastikan adapter mulai dari identity dan semua parameter tetap terhubung ke backward.
@pytest.mark.parametrize("mode", ["local", "past", "future"])
def test_zero_initialization_and_gradients(mode):
    config = ModelConfig(
        vocab_size=64, hidden_size=8, num_heads=2, intermediate_size=16, pad_token_id=0
    )
    model = GatedAdapter(config, rank=2, mode=mode)
    features = torch.randn(2, 1, 8)
    tokens = torch.randn(2, 5, 8)
    mask = torch.ones(2, 5, dtype=torch.bool)
    segments = torch.tensor([[0, 1, 1, 2, 2], [1, 1, 1, 0, 2]])
    result = model(features, tokens, mask, segments)
    torch.testing.assert_close(result.features, features, rtol=0, atol=0)
    result.features.square().sum().backward()
    assert model.up.weight.grad.abs().sum() > 0
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    with pytest.raises(ValueError):
        model(features, tokens, mask, torch.zeros_like(segments))


# Memastikan konteks sesudah token dapat mengubah gate token sebelumnya.
def test_future_gate_reads_later_token():
    config = ModelConfig(
        vocab_size=64, hidden_size=8, num_heads=2, intermediate_size=16, pad_token_id=0
    )
    model = GatedAdapter(config, rank=2, mode="future")
    with torch.no_grad():
        model.reader.key.weight.fill_(1)
        model.reader.token_gate.weight[:, :2].zero_()
        model.reader.token_gate.weight[:, 2:].fill_(1)
        model.reader.token_gate.bias.zero_()
    features, tokens = torch.zeros(1, 1, 8), torch.zeros(1, 3, 8)
    mask, segments = torch.ones(1, 3, dtype=torch.bool), torch.ones(
        1, 3, dtype=torch.long
    )
    first = model(features, tokens, mask, segments).token_gate_values
    tokens[:, 2] = 1
    second = model(features, tokens, mask, segments).token_gate_values
    assert second[0, 0] > first[0, 0]
    assert second[0, 2] == first[0, 2]
