import pytest
import torch
from transformers import Qwen3Model
from test_qwen import small_qwen_config, choice_tokenizer, choice_batch
from test_frozen import frozen_setup
from korean_decision.qwen import QwenBackbone, QwenDecisionModel, config_from_qwen
from korean_decision.lora import LoRALinear
from korean_decision.frozen import make_head, frozen_forward, feature_batch, fit_head
from korean_decision.model import decision_loss
from korean_decision.frozen import validate_cache


# Memastikan rank nol tidak menyisipkan LoRA dan skor sama dengan decoder asli.
def test_unadapted_qwen_has_no_lora(choice_tokenizer):
    backbone = Qwen3Model(small_qwen_config()).eval()
    encoder = QwenBackbone(backbone, config_from_qwen(backbone.config, 256))
    model = QwenDecisionModel(
        encoder, variant="baseline", head_rank=2, lora_rank=0
    ).eval()
    assert not any(isinstance(module, LoRALinear) for module in model.modules())
    assert not any(parameter.requires_grad for parameter in model.parameters())
    batch = choice_batch(choice_tokenizer)
    output = model(**batch)
    hidden = encoder(batch["input_ids"], batch["attention_mask"])
    last = batch["attention_mask"].long().sum(-1) - 1
    # Tokenizer fixture memakai padding kanan sehingga indeks ini adalah token terakhir.
    features = hidden[torch.arange(len(last)), last]
    weights = backbone.get_input_embeddings().weight[batch["label_ids"]]
    expected = torch.nn.functional.linear(features, weights).masked_fill(
        ~batch["candidate_mask"], 0
    )
    torch.testing.assert_close(output.logits, expected)


# Memastikan classifier mulai dari readout yang sama serta mendapat gradien tanpa mengubah cache.
def test_linear_classifier_learning_and_validation(frozen_setup):
    model, _, _, cache, _ = frozen_setup
    config = validate_cache(cache, "a" * 64)
    rows = cache["partitions"]["train"]
    original = rows[0]["tokens"].clone()
    batch = feature_batch(rows, len(cache["answer_weights"]))
    head = make_head(config, "linear", 2, cache["answer_weights"])
    before = frozen_forward(None, batch, cache["answer_weights"])
    after = frozen_forward(head, batch, cache["answer_weights"])
    torch.testing.assert_close(before.logits, after.logits)
    decision_loss(after, batch["targets"]).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()
    )
    assert sum(p.numel() for p in head.parameters()) == len(cache["answer_weights"]) * (
        config.hidden_size + 1
    )
    torch.testing.assert_close(original, rows[0]["tokens"], rtol=0, atol=0)
    with pytest.raises(ValueError):
        make_head(config, "linear", 2, None)
    with pytest.raises(ValueError):
        head(torch.zeros(2, 2, config.hidden_size))


# Memastikan checkpoint classifier linear dapat dipilih, disimpan, dan dimuat ulang.
def test_linear_classifier_fit(frozen_setup, tmp_path):
    _, _, _, cache, _ = frozen_setup
    config = validate_cache(cache, "a" * 64)
    result = fit_head(cache, config, "linear", tmp_path, rank=2, epochs=2, batch_size=2)
    assert result["status"] == "completed"
    assert result["optimizer_steps"] == 2
    assert result["initial"]["nll"] >= 0
    assert result["best"]["nll"] <= result["initial"]["nll"]
