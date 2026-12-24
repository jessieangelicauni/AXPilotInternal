"""Behavior of word layout, re-splitting, and the word-budget memory."""

import pytest
import torch
from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
from korean_decision.word_memory import install_word_memory, word_budget, word_layout_for, word_starts, word_sum
from korean_decision.words import resplit, split_choices, word_layout


# Membuat backbone hybrid acak yang sangat kecil; tidak ada unduhan.
def tiny_model():
    torch.manual_seed(0)
    config = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        layer_types=["linear_attention", "full_attention"], linear_num_key_heads=2,
        linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8)
    return Qwen3_5TextModel(config).eval()


# Tata letak kata harus sama untuk setiap pemisahan byte yang sama.
def test_layout_does_not_depend_on_split():
    whole = [t.encode() for t in ("나는", " 밥을", " 않았다", ".\n", "Answer")]
    split = [t.encode() for t in ("나", "는", " 밥", "을", " 않", "았다", ".", "\n", "Answer")]
    first, second = word_layout(whole), word_layout(split)
    assert first == ([0, 1, 2, 2, 3], [2, 2, 4, 4, 6])
    assert second == ([0, 0, 1, 1, 2, 2, 2, 3, 3], [2, 2, 2, 2, 4, 4, 4, 6, 6])


# Token khusus menjadi kata sendiri dan karakter yang terbelah tetap dihitung sekali.
def test_layout_special_and_partial_bytes():
    raw = "밥".encode()
    assert word_layout([None, raw[:2], raw[2:], None]) == ([0, 1, 1, 2], [1, 1, 1, 1])


# Pemisahan mempertahankan byte, hanya pada token yang diizinkan.
def test_resplit_preserves_text():
    words = [" 않았다", " 않", "았다", "가다", "가", "다"]
    vocabulary = {w.encode(): i for i, w in enumerate(words)}
    pieces = [w.encode() for w in (" 않았다", "가다")]
    assert split_choices(pieces[0], vocabulary) == [(1, 2)]
    assert resplit([0, 3], pieces, [True, False], vocabulary, rate=1, seed=0) == ([1, 2, 3], 1)
    with pytest.raises(ValueError):
        resplit([0], pieces, [True], vocabulary, rate=1, seed=0)


# Total per kata tidak berubah saat token digandakan, dan hanya token pertama yang meluruh.
def test_word_budget_totals():
    decay, beta = -torch.rand(1, 2, 3), torch.rand(1, 2, 3) * 0.9
    short, long = torch.tensor([[0, 1]]), torch.tensor([[0, 0, 0, 1]])
    pick, scale = [0, 0, 0, 1], torch.full((1, 2, 3), 1.7)
    d1, b1 = word_budget(decay, beta, short, scale, "decay_write")
    d2, b2 = word_budget(decay[:, pick], beta[:, pick], long, scale[:, pick], "decay_write")
    assert torch.allclose(word_sum(d1, short), word_sum(d2, long)[:, [0, 3]])
    keep1, keep2 = torch.log1p(-b1), word_sum(torch.log1p(-b2), long)[:, [0, 3]]
    assert torch.allclose(keep1, keep2, atol=1e-5)
    assert (d2[0, 1:3] == 0).all() and word_starts(long).tolist() == [[True, False, False, True]]


# Sifat utama: n tulisan identik dalam satu kata memberi state yang sama dengan satu tulisan.
@pytest.mark.parametrize("mode,exact", [("decay_write", True), ("decay", False), ("token", False)])
def test_repeated_writes_equal_one_write(mode, exact):
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule as rule

    torch.manual_seed(1)
    key, value = torch.randn(1, 3, 2, 8), torch.randn(1, 3, 2, 8)
    decay, beta = -torch.rand(1, 3, 2), torch.rand(1, 3, 2) * 0.9
    states = []
    for pick, layout in (([0, 1, 2], [[0, 1, 2]]), ([0, 1, 1, 1, 2], [[0, 1, 1, 1, 2]])):
        layout, d, b = torch.tensor(layout), decay[:, pick], beta[:, pick]
        if mode != "token":
            d, b = word_budget(d, b, layout, torch.full_like(d, 1.3), mode)
        states.append(rule(key[:, pick], key[:, pick], value[:, pick], g=d, beta=b,
                           output_final_state=True, use_qk_l2norm_in_kernel=True)[1])
    assert torch.allclose(states[0], states[1], atol=1e-5) == exact


# Mode token harus identik dengan implementasi resmi; mode kata memberi gradien pada skalanya.
def test_installed_layers():
    model, ids = tiny_model(), torch.randint(0, 64, (2, 9))
    reference = model(input_ids=ids, use_cache=False).last_hidden_state
    context = install_word_memory(model, "token")
    assert torch.equal(reference, model(input_ids=ids, use_cache=False).last_hidden_state)
    context = install_word_memory(model, "decay_write")
    with pytest.raises(ValueError, match="layout"):
        model(input_ids=ids, use_cache=False)
    layout = torch.tensor([[0, 0, 1, 2, 2, 2, 3, 4, 4]]).repeat(2, 1)
    with word_layout_for(context, layout, torch.full_like(layout, 2)):
        model(input_ids=ids, use_cache=False).last_hidden_state.square().sum().backward()
    scale = next(m for m in model.modules() if hasattr(m, "word_scale")).word_scale
    assert scale.exponent.grad.abs().sum() > 0 and context.word_ids is None


# Backbone attention saja ditolak agar kontrol tidak diam-diam memakai memori kata.
def test_attention_only_rejected():
    with pytest.raises(ValueError, match="no Gated DeltaNet"):
        install_word_memory(torch.nn.Linear(2, 2))
