"""Behavior tests for the experimental head; no pretrained downloads."""

import copy
from unittest.mock import patch
import pytest
import torch
from transformers import Qwen3Config, Qwen3Model
from korean_decision.qwen import QwenBackbone, config_from_qwen
from korean_decision.attention_head import AttentionConfig, AttentionHead, attention_parameter_count
from korean_decision.attention_loss import classification_loss
from korean_decision.attention_model import AttentionDecisionModel
from korean_decision.attention_data import make_token_targets
from korean_decision.attention_checkpoint import save_attention_head, load_attention_head


# Menyediakan fitur dan anotasi buatan dengan padding untuk menguji semua komponen.
def sample():
    features = torch.randn(2, 5, 16)
    mask = torch.tensor([[True, True, True, False, False], [True] * 5])
    negation = torch.full((2, 5), -100, dtype=torch.long)
    predicate = negation.clone()
    negation[mask] = 0
    predicate[mask] = 0
    negation[:, 0] = 1
    predicate[:, 1] = 1
    attention_targets = torch.full((2, 5, 5), -100, dtype=torch.long)
    for row in range(2):
        attention_targets[row, 0, mask[row]] = 0
        attention_targets[row, 0, 1] = 1
    return features, mask, {"negation_targets": negation, "predicate_targets": predicate,
                            "attention_targets": attention_targets}


# Memastikan setiap varian dapat belajar dan probabilitasnya dinormalisasi.
@pytest.mark.parametrize("variant", ["linear", "mlp", "attention_pooling", "auxiliary", "sigmoid_attention"])
def test_variants_forward_backward(variant):
    features, mask, annotations = sample()
    head = AttentionHead(AttentionConfig(16, 3, 4), variant)
    output = head(features, mask)
    if variant not in ("sigmoid_attention", "auxiliary"):
        annotations = {}
    loss, parts = classification_loss(output, torch.tensor([0, 2]), mask, **annotations)
    loss.backward()
    assert output.logits.shape == (2, 3)
    torch.testing.assert_close(output.probabilities.sum(-1), torch.ones(2))
    assert torch.equal(output.pooling_weights[~mask], torch.zeros(2))
    for name, parameter in head.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    assert parts["decision"].item() > 0


# Memastikan padding tidak mengubah keluaran dan tidak mendapat gradien.
@pytest.mark.parametrize("variant", ["linear", "mlp", "attention_pooling", "auxiliary", "sigmoid_attention"])
def test_padding_invariance(variant):
    features, mask, _ = sample()
    head = AttentionHead(AttentionConfig(16, 3, 4), variant)
    changed = features.clone()
    changed[~mask] = 1000
    torch.testing.assert_close(head(features, mask).logits, head(changed, mask).logits)
    one = features[:1, :3]
    torch.testing.assert_close(head(features[:1], mask[:1]).logits,
                               head(one, mask[:1, :3]).logits)
    features.requires_grad_()
    head(features, mask).logits.square().sum().backward()
    assert (features.grad[~mask] == 0).all()


# Memeriksa bahwa update benar-benar mengikuti perhitungan hubungan yang diprediksi.
def test_attention_residual_update_matches_operations():
    features, mask, _ = sample()
    head = AttentionHead(AttentionConfig(16, 3, 4))
    output = head(features, mask)
    hidden = features.masked_fill(~mask[..., None], 0)
    ffn_features = torch.nn.functional.gelu(head.ffn_in(head.ffn_norm(hidden)))
    hidden = hidden + head.ffn_out(ffn_features)
    negation_attention_weights = output.attention_weights * output.negation_logits.sigmoid()[..., None]
    attention_output = negation_attention_weights.transpose(1, 2) @ head.value(ffn_features)
    attention_output = attention_output / (1 + negation_attention_weights.sum(1)[..., None])
    residual_update = head.ffn_out(torch.nn.functional.gelu(head.residual_projection(ffn_features)) * attention_output)
    expected = (hidden + output.predicate_logits.sigmoid()[..., None] * residual_update)
    expected = expected.masked_fill(~mask[..., None], 0)
    torch.testing.assert_close(output.token_features, expected)
    assert (output.token_features[mask] - features[mask]).abs().max() > 0
    assert (output.attention_weights[0, 3:, :] == 0).all()
    assert (output.attention_weights[0, :, 3:] == 0).all()


# Memastikan kontrol memakai proyeksi token bersama tanpa update dari hubungan.
def test_auxiliary_control_preserves_features():
    features, mask, _ = sample()
    head = AttentionHead(AttentionConfig(16, 3, 4), "auxiliary")
    output = head(features, mask)
    hidden = features.masked_fill(~mask[..., None], 0)
    ffn_features = torch.nn.functional.gelu(head.ffn_in(head.ffn_norm(hidden)))
    expected = (hidden + head.ffn_out(ffn_features)).masked_fill(~mask[..., None], 0)
    torch.testing.assert_close(output.token_features, expected)
    assert output.attention_logits is not None


# Menguji ablasi hubungan seragam dan pengacakan, termasuk gradien yang tetap valid.
@pytest.mark.parametrize("mode", ["uniform", "shifted"])
def test_attention_ablations(mode):
    features, mask, annotations = sample()
    head = AttentionHead(AttentionConfig(16, 3, 4), attention_mode=mode)
    output = head(features, mask)
    reference = copy.deepcopy(head)
    reference.attention_mode = "learned"
    original = reference(features, mask).attention_weights
    if mode == "uniform":
        row = output.attention_weights[0, :3, :3]
        torch.testing.assert_close(row, row.mean(-1, keepdim=True).expand_as(row))
        torch.testing.assert_close(output.attention_weights.sum(-1), original.sum(-1))
    else:
        torch.testing.assert_close(output.attention_weights[0, :3, :3],
                                   original[0, :3, :3][:, torch.tensor([2, 0, 1])])
    loss, _ = classification_loss(output, torch.tensor([0, 1]), mask, **annotations)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())


# Memastikan rumus jumlah parameter sesuai tensor aktual dan MLP mendekati anggaran sigmoid attention.
@pytest.mark.parametrize("hidden,ffn,classes", [(16, 4, 3), (32, 8, 2), (1024, 32, 3)])
def test_parameter_counts(hidden, ffn, classes):
    config = AttentionConfig(hidden, classes, ffn)
    head = AttentionHead(config)
    count = sum(p.numel() for p in head.parameters())
    assert count == attention_parameter_count(config)
    mlp_count = sum(p.numel() for p in AttentionHead(config, "mlp").parameters())
    assert abs(mlp_count - count) <= (hidden + classes + 1) / 2 + 1


# Menolak NaN dan Inf sebelum merusak perhitungan berikutnya.
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_features(value):
    features, mask, _ = sample()
    features[0, 0, 0] = value
    with pytest.raises(FloatingPointError):
        AttentionHead(AttentionConfig(16, 3, 4))(features, mask)


# Menolak ukuran konfigurasi yang salah.
@pytest.mark.parametrize("settings", [{"hidden_size": 0}, {"num_classes": 1},
                                    {"ffn_size": True}, {"ffn_size": 2.5}])
def test_invalid_config(settings):
    with pytest.raises(ValueError):
        AttentionConfig(**settings)


# Menolak mask kosong, tipe salah, dan fitur dengan bentuk yang keliru.
def test_invalid_features_and_masks():
    features, mask, _ = sample()
    head = AttentionHead(AttentionConfig(16, 3, 4))
    for bad in (features[:, :, :8], features[0], features[:0]):
        with pytest.raises(ValueError):
            head(bad, mask)
    with pytest.raises(TypeError):
        head(features.long(), mask)
    with pytest.raises(TypeError):
        head(features, mask.long())
    with pytest.raises(ValueError):
        head(features, torch.zeros_like(mask))
    with pytest.raises(ValueError):
        AttentionHead(AttentionConfig(16), "linear", "uniform")
    with pytest.raises(ValueError):
        AttentionHead(AttentionConfig(16), "unknown")


# Memeriksa loss hanya memakai label anotasi yang tersedia.
def test_partial_and_missing_annotations():
    features, mask, _ = sample()
    output = AttentionHead(AttentionConfig(16, 3, 4))(features, mask)
    labels = torch.tensor([1, 2])
    base, _ = classification_loss(output, labels, mask)
    unknown = torch.full_like(mask, -100, dtype=torch.long)
    total, parts = classification_loss(output, labels, mask, negation_targets=unknown)
    torch.testing.assert_close(base, total)
    assert parts["negation"].item() == 0
    partial = unknown.clone()
    partial[0, 0] = 1
    _, parts = classification_loss(output, labels, mask, negation_targets=partial)
    expected = torch.nn.functional.softplus(-output.negation_logits[0, 0])
    torch.testing.assert_close(parts["negation"], expected)


# Menolak label salah, anotasi pada padding, dan bobot loss yang tidak valid.
def test_invalid_losses():
    features, mask, annotations = sample()
    head = AttentionHead(AttentionConfig(16, 3, 4))
    output = head(features, mask)
    for labels in (torch.tensor([-1, 2]), torch.tensor([0, 3])):
        with pytest.raises(ValueError):
            classification_loss(output, labels, mask)
    with pytest.raises(TypeError):
        classification_loss(output, torch.tensor([0., 1.]), mask)
    for weight in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            classification_loss(output, torch.tensor([0, 1]), mask, annotation_weight=weight)
    for bad in (2, 0):
        targets = annotations["negation_targets"].clone()
        if bad == 2:
            targets[0, 0] = 2
        else:
            targets[0, 4] = 0
        with pytest.raises(ValueError):
            classification_loss(output, torch.tensor([0, 1]), mask, negation_targets=targets)
    with pytest.raises(ValueError):
        classification_loss(AttentionHead(AttentionConfig(16), "linear")(features, mask),
                   torch.tensor([0, 1]), mask, **annotations)


# Membuat backbone Qwen kecil untuk menguji jalur integrasi asli tanpa unduhan.
def tiny_encoder():
    config = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8, max_position_embeddings=32, pad_token_id=0,
        eos_token_id=2, tie_word_embeddings=True, attention_dropout=0.2)
    return QwenBackbone(Qwen3Model(config), config_from_qwen(config, max_length=32))


# Memastikan backbone dipanggil sekali, tetap eval, dan tidak mendapat gradien.
def test_frozen_qwen_integration():
    model = AttentionDecisionModel(tiny_encoder(), AttentionConfig(16, 3, 4)).train()
    assert not model.encoder.training
    assert not model.encoder.backbone.training
    ids = torch.tensor([[3, 4, 5, 6, 0]])
    attention = ids != 0
    text = torch.tensor([[True, True, True, False, False]])
    with patch.object(model.encoder, "forward", wraps=model.encoder.forward) as call:
        first = model(ids, attention, text)
        assert call.call_count == 1
    second = model(ids, attention, text)
    torch.testing.assert_close(first.logits, second.logits)
    loss, _ = classification_loss(first, torch.tensor([1]), text)
    loss.backward()
    assert all(p.grad is None and not p.requires_grad for p in model.encoder.parameters())
    assert all(p.grad is not None for p in model.head.parameters())
    with pytest.raises(ValueError):
        model(ids, attention, torch.ones_like(attention))


# Memastikan checkpoint hanya memuat head yang sesuai identitas backbone.
@pytest.mark.parametrize("variant", ["linear", "mlp", "attention_pooling", "auxiliary", "sigmoid_attention"])
def test_checkpoint_roundtrip(tmp_path, variant):
    features, mask, _ = sample()
    head = AttentionHead(AttentionConfig(16, 3, 4), variant).eval()
    path = tmp_path / "head.pt"
    save_attention_head(head, path, backbone_id="diagnostic", revision="test")
    loaded = load_attention_head(path, backbone_id="diagnostic", revision="test")
    torch.testing.assert_close(head(features, mask).logits, loaded(features, mask).logits)
    with pytest.raises(ValueError):
        load_attention_head(path, backbone_id="other", revision="test")
    head = AttentionHead(AttentionConfig(16, 3, 4))
    with torch.no_grad():
        head.classifier.weight[0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        save_attention_head(head, path, backbone_id="diagnostic", revision="test")
    # Checkpoint valid sebelumnya tetap dapat dibaca setelah penolakan NaN.
    load_attention_head(path, backbone_id="diagnostic", revision="test")


# Memeriksa target dari offset karakter dan kalimat tanpa negasi.
def test_annotation_alignment():
    mask = torch.tensor([True, True, False])
    targets = make_token_targets("안 먹다", [(0, 1), (2, 4), (0, 0)], mask,
                                 [(0, 1)], [(2, 4)], [[(2, 4)]])
    assert targets["negation_targets"].tolist() == [1, 0, -100]
    assert targets["predicate_targets"].tolist() == [0, 1, -100]
    assert targets["attention_targets"][0].tolist() == [0, 1, -100]
    assert (targets["attention_targets"][1:] == -100).all()
    empty = make_token_targets("안 먹다", [(0, 1), (2, 4), (0, 0)], mask, [], [], [])
    assert (empty["attention_targets"] == -100).all()


# Memakai batas token asli Qwen3-0.6B, yang menyertakan spasi di depan kata.
@pytest.mark.parametrize("text,offsets,word,expected", [
    ("나는 밥을 안 먹었다.", [(0, 1), (1, 2), (2, 4), (3, 4), (4, 5), (5, 7), (7, 9), (8, 9), (9, 11), (11, 12)],
     "안", [5]),
    ("나는 밥을 먹지 않았다.", [(0, 1), (1, 2), (2, 4), (3, 4), (4, 5), (5, 7), (6, 7), (7, 8), (8, 11), (11, 12), (12, 13)],
     "않았다", [8, 9]),
    ("돈이 없다.", [(0, 1), (1, 2), (2, 5), (5, 6)], "없다", [2]),
])
def test_annotation_accepts_leading_space_tokens(text, offsets, word, expected):
    start = text.index(word)
    mask = torch.ones(len(offsets), dtype=torch.bool)
    targets = make_token_targets(text, offsets, mask, [(start, start + len(word))], [], [[]])
    assert targets["negation_targets"].nonzero().flatten().tolist() == expected


# Akar negasi yang menyatu dengan akhiran tetap ditolak; penilai menandai seluruh kata.
def test_annotation_rejects_stem_inside_token():
    mask = torch.ones(4, dtype=torch.bool)
    with pytest.raises(ValueError, match="cuts through"):
        make_token_targets("돈이 없다.", [(0, 1), (1, 2), (2, 5), (5, 6)], mask, [(3, 4)], [], [[]])


# Menolak anotasi yang terpotong tokenizer, di luar teks, atau tidak lengkap.
def test_invalid_annotations():
    args = ("안 먹다", [(0, 1), (2, 4)], torch.tensor([True, True]))
    for negation_spans, predicate_spans, attention_targets in (
        ([(0, 1)], [], []), ([(0, 1)], [], [[(2, 3)]]),
        ([(0, 5)], [], [[]]), ([(1, 2)], [], [[]]),
        ([(0, 1), (0, 1)], [], [[], []]),
    ):
        with pytest.raises(ValueError):
            make_token_targets(*args, negation_spans, predicate_spans, attention_targets)


# Membuktikan anotasi kontrol melatih fitur yang benar-benar dipakai classifier.
def test_auxiliary_supervision_reaches_decision_features():
    features, mask, annotations = sample()
    head = AttentionHead(AttentionConfig(16, 3, 4), "auxiliary")
    optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
    before = head(features, mask).logits.detach().clone()
    output = head(features, mask)
    _, parts = classification_loss(output, torch.tensor([0, 1]), mask, **annotations)
    annotation_only = parts["negation"] + parts["predicate"] + parts["attention"]
    annotation_only.backward()
    assert head.ffn_in.weight.grad.abs().sum() > 0
    assert head.ffn_out.weight.grad.abs().sum() > 0
    assert head.classifier.weight.grad is None
    optimizer.step()
    assert not torch.allclose(before, head(features, mask).logits)


# Menolak mask loss yang berbeda, termasuk ketika bobot token mengalami underflow.
def test_loss_requires_exact_forward_mask():
    features, mask, _ = sample()
    output = AttentionHead(AttentionConfig(16, 3, 4))(features, mask)
    output.pooling_weights[0, 1] = 0
    changed = mask.clone()
    changed[0, 1] = False
    with pytest.raises(ValueError):
        classification_loss(output, torch.tensor([0, 1]), changed)


# Memastikan head FP32 menerima fitur BF16 dari backbone beku.
def test_bfloat16_backbone_with_float32_head():
    encoder = tiny_encoder().to(dtype=torch.bfloat16)
    model = AttentionDecisionModel(encoder, AttentionConfig(16, 3, 4)).train()
    ids = torch.tensor([[3, 4, 5]])
    mask = torch.ones_like(ids, dtype=torch.bool)
    output = model(ids, mask, mask)
    assert output.logits.dtype == torch.float32
    loss, _ = classification_loss(output, torch.tensor([1]), mask)
    loss.backward()
    assert all(p.grad is None for p in encoder.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.head.parameters())
