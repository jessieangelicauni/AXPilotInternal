import copy
from dataclasses import asdict
import os
from pathlib import Path
from unittest.mock import patch
import pytest
import torch
from transformers import BertTokenizer, Qwen3Config, Qwen3ForCausalLM, Qwen3Model
from korean_decision.qwen import (
    QwenBackbone,
    QwenDecisionModel,
    config_from_qwen,
    load_qwen3,
)
from korean_decision.prompts import tokenize_choices, get_label_ids, make_prompt
from korean_decision.model import decision_loss
from korean_decision.training import (
    Trainer,
    TrainConfig,
    load_checkpoint,
    load_model_weights,
)
from korean_decision.lora import LoRALinear, add_lora


# Membuat config Qwen sangat kecil agar tes mekanisme tidak membutuhkan bobot 0.6B.
def small_qwen_config():
    return Qwen3Config(
        vocab_size=128,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=256,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
        tie_word_embeddings=True,
        attention_dropout=0.0,
    )


# Menyediakan tokenizer lokal yang tetap memiliki token A sampai Z yang berbeda.
@pytest.fixture
def choice_tokenizer(tmp_path):
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + list(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    )
    vocabulary += [
        "Read",
        "the",
        "passage",
        "and",
        "choose",
        "one",
        "answer",
        ".",
        ":",
        "Passage",
        "Question",
        "Options",
        "Answer",
        "yes",
        "no",
        "hello",
        "good",
        "bad",
    ]
    path = tmp_path / "vocab.txt"
    path.write_text("\n".join(vocabulary), encoding="utf-8")
    return BertTokenizer(str(path), do_lower_case=False)


# Membuat input dengan dua dan tiga pilihan agar padding pilihan ikut diuji.
def choice_batch(tokenizer):
    return tokenize_choices(
        tokenizer,
        ["hello", "hello good"],
        ["good?", "bad?"],
        [["yes", "no"], ["good", "bad", "hello"]],
        max_length=256,
    )


# Menyiapkan model Qwen kecil dengan pilihan arsitektur yang ingin diperiksa.
def small_model(variant="baseline", rank=2):
    backbone = Qwen3Model(small_qwen_config())
    config = config_from_qwen(backbone.config, max_length=256)
    return QwenDecisionModel(
        QwenBackbone(backbone, config), variant=variant, lora_rank=rank, lora_alpha=4
    )


# Memastikan satu forward Qwen menghasilkan skor pilihan yang sesuai dengan LM head aslinya.
def test_qwen_baseline_matches_lm_logits_in_one_call(choice_tokenizer):
    reference = Qwen3ForCausalLM(small_qwen_config()).eval()
    encoder = QwenBackbone(
        reference.model, config_from_qwen(reference.config, max_length=256)
    )
    model = QwenDecisionModel(encoder, variant="baseline", lora_rank=2).eval()
    batch = choice_batch(choice_tokenizer)
    with patch.object(
        Qwen3ForCausalLM, "generate", side_effect=AssertionError("generation forbidden")
    ):
        with patch.object(
            model.encoder.backbone, "forward", wraps=model.encoder.backbone.forward
        ) as forward:
            output = model(**batch)
            assert forward.call_count == 1
    positions = torch.arange(batch["input_ids"].shape[1]).expand(2, -1)
    last = positions.masked_fill(~batch["attention_mask"], -1).max(-1).values
    expected = reference(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"].long(),
        use_cache=False,
    ).logits[torch.arange(2), last][:, batch["label_ids"]]
    expected = expected.masked_fill(~batch["candidate_mask"], 0)
    torch.testing.assert_close(output.logits, expected, atol=1e-6, rtol=1e-5)
    assert output.probabilities[0, 2] == 0
    torch.testing.assert_close(output.probabilities.sum(-1), torch.ones(2))


# Memastikan LoRA dimulai tanpa mengubah hasil dan tidak membuka bobot pretrained.
def test_lora_initial_identity_and_frozen_base():
    base = torch.nn.Linear(5, 3)
    inputs = torch.randn(2, 5)
    expected = base(inputs).detach()
    layer = LoRALinear(base, rank=2, alpha=4)
    torch.testing.assert_close(layer(inputs), expected, atol=0, rtol=0)
    layer(inputs).square().sum().backward()
    assert base.weight.grad is None
    assert layer.adapter_up.grad is not None
    assert layer.adapter_down.grad is not None
    assert layer.adapter_up.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        add_lora(torch.nn.Linear(2, 2))


# Memastikan varian Qwen dapat menghitung loss dan gradien dengan hanya parameter yang dipilih.
@pytest.mark.parametrize("variant", ["baseline", "gated", "mlp"])
def test_qwen_variants_forward_backward(choice_tokenizer, variant):
    model = small_model(variant)
    batch = choice_batch(choice_tokenizer)
    loss = decision_loss(model(**batch), torch.tensor([0, 1]))
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
        else:
            assert parameter.grad is None, name
    assert not model.encoder.backbone.embed_tokens.weight.requires_grad


# Memastikan semua aturan gated update tetap dapat dipakai dengan vektor Qwen.
@pytest.mark.parametrize(
    "mode", ["projection", "gated_linear", "residual_mlp", "identity"]
)
def test_qwen_update_modes(choice_tokenizer, mode):
    backbone = Qwen3Model(small_qwen_config())
    model = QwenDecisionModel(
        QwenBackbone(backbone, config_from_qwen(backbone.config, 256)),
        variant="gated",
        update_type=mode,
        lora_rank=2,
    )
    decision_loss(
        model(**choice_batch(choice_tokenizer)), torch.tensor([0, 1])
    ).backward()
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


# Memastikan pemindahan padding kiri atau kanan tidak mengubah jawaban untuk teks yang sama.
def test_qwen_last_valid_token_padding(choice_tokenizer):
    model = small_model("gated").eval()
    right = choice_batch(choice_tokenizer)
    choice_tokenizer.padding_side = "left"
    left = choice_batch(choice_tokenizer)
    torch.testing.assert_close(
        model(**right).logits, model(**left).logits, atol=1e-6, rtol=1e-5
    )


# Memastikan prompt yang terlalu panjang atau pilihan yang rusak ditolak tanpa dipotong.
def test_joint_prompt_validation(choice_tokenizer):
    with pytest.raises(ValueError, match="no text was truncated"):
        tokenize_choices(
            choice_tokenizer, ["hello " * 80], ["good"], [["yes", "no"]], max_length=10
        )
    with pytest.raises(ValueError):
        make_prompt("hello", "good", ["yes", "yes"])
    with pytest.raises(ValueError):
        make_prompt("hello", "good", ["yes"])
    with pytest.raises(ValueError):
        tokenize_choices(choice_tokenizer, ["hello"], [], [["yes", "no"]])
    assert len(get_label_ids(choice_tokenizer)) == 26


# Memastikan data masukan dan label pilihan yang tidak valid tidak lolos ke Qwen.
@pytest.mark.parametrize(
    "kind",
    [
        "label_type",
        "duplicate_labels",
        "label_range",
        "empty_mask",
        "missing_choices",
        "nan_temperature",
    ],
)
def test_qwen_input_validation(choice_tokenizer, kind):
    model = small_model()
    batch = choice_batch(choice_tokenizer)
    if kind == "label_type":
        batch["label_ids"] = batch["label_ids"].float()
    if kind == "duplicate_labels":
        batch["label_ids"][1] = batch["label_ids"][0]
    if kind == "label_range":
        batch["label_ids"][1] = 999
    if kind == "empty_mask":
        batch["attention_mask"][0] = False
    if kind == "missing_choices":
        batch["candidate_mask"][0] = False
    if kind == "nan_temperature":
        model.temperature.fill_(float("nan"))
    with pytest.raises((ValueError, TypeError, FloatingPointError)):
        model(**batch)


# Memastikan checkpoint adapter hanya memuat bobot yang perlu dan terikat ke backbone yang benar.
def test_qwen_adapter_checkpoint_binding(choice_tokenizer):
    model = small_model("gated")
    model.encoder.provenance = dict(
        initialization="pretrained",
        checkpoint="unit-test",
        revision="a" * 40,
        resolved_revision="a" * 40,
        load_dtype="float32",
    )
    weights, kind = model.checkpoint_state()
    assert kind == "trainable_only"
    assert not any("base.weight" in name or "embed_tokens" in name for name in weights)
    checkpoint = dict(
        weights_kind=kind,
        model=weights,
        experiment=dict(backbone=model.encoder.provenance),
    )
    clone = copy.deepcopy(model)
    load_model_weights(clone, checkpoint)
    torch.testing.assert_close(
        model(**choice_batch(choice_tokenizer)).logits,
        clone(**choice_batch(choice_tokenizer)).logits,
    )
    clone.encoder.provenance["revision"] = "b" * 40
    with pytest.raises(ValueError, match="identity mismatch"):
        load_model_weights(clone, checkpoint)
    checkpoint["model"] = dict(weights)
    checkpoint["model"].pop("temperature")
    with pytest.raises(ValueError):
        load_model_weights(model, checkpoint)


# Memastikan Trainer mempertahankan bobot dasar beku dan bisa melanjutkan training Qwen kecil.
def test_qwen_trainer_resume(choice_tokenizer, tmp_path):
    model = small_model("gated")
    initial = copy.deepcopy(model.state_dict())
    # Setiap split memakai grup berbeda supaya pemeriksaan kebocoran tetap aktif.
    train = [
        dict(
            id="train" + str(index),
            group_id="train" + str(index),
            source="unit",
            split="train",
            state="train hello " + str(index),
            question="good?",
            options=["yes", "no"],
            target=index % 2,
        )
        for index in range(4)
    ]
    selection = [
        dict(
            row,
            id="selection" + str(index),
            group_id="selection" + str(index),
            state="selection hello " + str(index),
            split="selection",
        )
        for index, row in enumerate(train)
    ]

    # Menyiapkan batch prompt dengan tokenizer lokal agar tes training tidak mengunduh data.
    def make_batch(rows):
        return tokenize_choices(
            choice_tokenizer,
            [row["state"] for row in rows],
            [row["question"] for row in rows],
            [row["options"] for row in rows],
            max_length=256,
        )

    config = TrainConfig(
        device="cpu", amp="none", epochs=1, batch_size=1, accumulation=2
    )
    trainer = Trainer(model, make_batch, train, selection, config, tmp_path / "run")
    assert not model.encoder.backbone.embed_tokens.weight.requires_grad
    assert trainer.fit(stop_after_steps=1)["status"] == "partial"
    resumed = small_model("gated")
    resumed.load_state_dict(initial)
    second = Trainer(resumed, make_batch, train, selection, config, tmp_path / "run")
    assert second.fit(resume=tmp_path / "run/partial.pt")["status"] == "completed"
    assert load_checkpoint(tmp_path / "run/best.pt")["weights_kind"] == "full"


# Memastikan loader membaca file pretrained lokal yang nyata, bukan membuat encoder acak sebagai pengganti.
def test_qwen_local_pretrained_loader(choice_tokenizer, tmp_path):
    directory = tmp_path / "local_qwen"
    reference = Qwen3ForCausalLM(small_qwen_config())
    reference.save_pretrained(directory)
    choice_tokenizer.save_pretrained(directory)
    encoder, tokenizer = load_qwen3(
        checkpoint=str(directory), max_length=256, load_dtype="float32"
    )
    assert encoder.provenance["initialization"] == "pretrained"
    torch.testing.assert_close(
        encoder.backbone.embed_tokens.weight, reference.model.embed_tokens.weight
    )
    model = QwenDecisionModel(encoder, lora_rank=2)
    decision_loss(model(**choice_batch(tokenizer)), torch.tensor([0, 1])).backward()


# Memeriksa checkpoint Qwen 0.6B asli hanya jika pengguna telah menaruhnya di cache dan mengaktifkan tes.
@pytest.mark.skipif(
    os.environ.get("RUN_QWEN_TESTS") != "1",
    reason="real Qwen weights opt-in; not downloaded by tests",
)
def test_actual_cached_qwen(choice_tokenizer):
    encoder, tokenizer = load_qwen3(local_files_only=True, max_length=128)
    model = QwenDecisionModel(encoder, lora_rank=2)
    batch = tokenize_choices(
        tokenizer,
        ["민수는 집에 있다."],
        ["민수는 집에 있습니까?"],
        [["예", "아니요"]],
        max_length=128,
    )
    loss = decision_loss(model(**batch), torch.tensor([0]))
    loss.backward()
    assert torch.isfinite(loss)


# Memastikan identity update cocok dengan baseline ketika bobot dasarnya sama.
def test_qwen_identity_update_matches_baseline(choice_tokenizer):
    raw = Qwen3Model(small_qwen_config())
    config = config_from_qwen(raw.config, max_length=256)
    first = QwenDecisionModel(
        QwenBackbone(copy.deepcopy(raw), config), variant="baseline", lora_rank=2
    ).eval()
    second = QwenDecisionModel(
        QwenBackbone(copy.deepcopy(raw), config),
        variant="gated",
        update_type="identity",
        lora_rank=2,
    ).eval()
    batch = choice_batch(choice_tokenizer)
    torch.testing.assert_close(
        first(**batch).logits, second(**batch).logits, atol=0, rtol=0
    )


# Memastikan bobot dasar BF16 dapat dipakai bersama adapter FP32 tanpa kesalahan dtype.
def test_qwen_bfloat16_base_with_float32_adapters(choice_tokenizer):
    raw = Qwen3Model(small_qwen_config()).to(dtype=torch.bfloat16)
    config = config_from_qwen(raw.config, max_length=256)
    model = QwenDecisionModel(QwenBackbone(raw, config), variant="gated", lora_rank=2)
    output = model(**choice_batch(choice_tokenizer))
    assert output.logits.dtype == torch.float32
    assert (
        model.encoder.backbone.layers[0].self_attn.q_proj.adapter_down.dtype
        == torch.float32
    )
    decision_loss(output, torch.tensor([0, 1])).backward()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
