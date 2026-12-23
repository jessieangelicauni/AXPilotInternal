import pytest
import torch
from korean_decision import ModelConfig
from korean_decision.validation import masked_softmax, shape


# Memastikan pengaturan model dengan tipe atau nilai yang salah ditolak.
@pytest.mark.parametrize(
    "field,value",
    [
        ("hidden_size", 15),
        ("num_layers", 0),
        ("num_features", -1),
        ("dropout", 1),
        ("temperature", 0),
        ("temperature", float("nan")),
        ("dropout", float("inf")),
        ("pad_token_id", 151936),
        ("num_heads", True),
        ("check_finite", 1),
    ],
)
def test_invalid_config(field, value):
    with pytest.raises(ValueError):
        ModelConfig(**{field: value})


# Memastikan masked softmax stabil pada skor ekstrem dan tetap menghasilkan gradien yang
# valid.
def test_masked_softmax_extreme_values_and_gradients():
    logits = torch.tensor([[1e20, -1e20, 5.0], [1.0, 2.0, 3.0]], requires_grad=True)
    mask = torch.tensor([[True, True, False], [True, False, True]])
    probabilities = masked_softmax(logits, mask)
    torch.testing.assert_close(probabilities.sum(-1), torch.ones(2))
    assert (probabilities[~mask] == 0).all()
    probabilities[:, 0].sum().backward()
    assert torch.isfinite(logits.grad).all()


# Memastikan masked softmax menolak skor berisi NaN atau Inf.
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_softmax_nonfinite(value):
    with pytest.raises(FloatingPointError):
        masked_softmax(torch.tensor([[value, 1.0]]), torch.ones(1, 2, dtype=torch.bool))


# Memastikan softmax menolak baris yang tidak memiliki satu pun pilihan valid.
def test_softmax_rejects_empty_slice():
    with pytest.raises(ValueError):
        masked_softmax(torch.ones(2, 3), torch.zeros(2, 3, dtype=torch.bool))


# Memastikan pemeriksaan bentuk tensor menolak ukuran yang tidak sesuai.
def test_shape_assertion():
    with pytest.raises(ValueError):
        shape(torch.zeros(2, 3), (3, 2), "test")
