import copy
import pytest
import torch
from test_qwen import choice_tokenizer, small_model
from korean_decision.prompts import tokenize_choices
from korean_decision.model import decision_loss
from korean_decision.frozen import (
    extract_features,
    save_tensors,
    load_features,
    validate_cache,
    feature_batch,
    frozen_forward,
    make_head,
    fit_head,
)


# Menyiapkan cache kecil dengan panjang teks serta jumlah pilihan yang berbeda.
@pytest.fixture
def frozen_setup(choice_tokenizer):
    model = small_model("baseline")
    rows = {}
    for split in ["train", "selection"]:
        rows[split] = [
            dict(
                id=split + str(i),
                group_id=split + str(i),
                source="unit",
                split=split,
                state=split + " hello " * (i + 1),
                question="good?",
                options=["yes", "no"] if i == 0 else ["yes", "no", "hello"],
                target=i,
            )
            for i in range(2)
        ]

    # Membuat prompt tanpa memberikan target pada model sumber.
    def make_batch(items):
        return tokenize_choices(
            choice_tokenizer,
            [row["state"] for row in items],
            [row["question"] for row in items],
            [row["options"] for row in items],
            max_length=256,
        )

    previous = copy.deepcopy(model.state_dict())
    cache = extract_features(model, make_batch, rows, "a" * 64, batch_size=2)
    return model, make_batch, rows, cache, previous


# Memastikan replay cache sama dengan model penuh dan backward hanya mengubah head.
def test_cache_replay_and_frozen_source(frozen_setup):
    model, make_batch, rows, cache, previous = frozen_setup
    entries = cache["partitions"]["selection"]
    batch = feature_batch(entries, len(cache["answer_weights"]))
    reference = model(**make_batch(rows["selection"]))
    replay = frozen_forward(None, batch, cache["answer_weights"])
    torch.testing.assert_close(replay.logits, reference.logits)
    config = validate_cache(cache, "a" * 64)
    head = make_head(config, "future", 2)
    loss = decision_loss(
        frozen_forward(head, batch, cache["answer_weights"]), batch["targets"]
    )
    loss.backward()
    assert all(
        value.grad is not None and torch.isfinite(value.grad).all()
        for value in head.parameters()
    )
    assert all(
        not value.requires_grad and value.grad is None for value in model.parameters()
    )
    assert not cache["answer_weights"].requires_grad
    for key, value in previous.items():
        torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)


# Menolak cache dengan sumber berbeda, target salah, dan fitur tidak valid.
def test_cache_validation(frozen_setup, tmp_path):
    _, _, _, cache, _ = frozen_setup
    path = tmp_path / "features.pt"
    save_tensors(path, cache)
    load_features(path, "a" * 64)
    with pytest.raises(ValueError, match="source"):
        load_features(path, "b" * 64)
    changed = copy.deepcopy(cache)
    changed["partitions"]["train"][0]["target"] = 999
    with pytest.raises(ValueError, match="target"):
        validate_cache(changed, "a" * 64)
    changed = copy.deepcopy(cache)
    changed["partitions"]["train"][0]["tokens"][0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        validate_cache(changed, "a" * 64)


# Memastikan checkpoint terbaik benar-benar dapat dimuat dan budget head sama untuk arah konteks.
def test_head_training_and_checkpoint(frozen_setup, tmp_path):
    _, _, _, cache, _ = frozen_setup
    cache["cache_file_sha256"] = "c" * 64
    config = validate_cache(cache, "a" * 64)
    weights = cache["answer_weights"].clone()
    result = fit_head(
        cache, config, "future", tmp_path / "head", rank=2, epochs=3, batch_size=2
    )
    assert result["optimizer_steps"] == 3
    assert 0 <= result["best_epoch"] <= 3
    saved = torch.load(tmp_path / "head/best.pt", weights_only=True)
    assert saved["protocol"]["cache_sha256"] == "c" * 64
    assert saved["epoch"] == result["best_epoch"]
    torch.testing.assert_close(weights, cache["answer_weights"], rtol=0, atol=0)
    torch.manual_seed(42)
    past = make_head(config, "past", 2)
    torch.manual_seed(42)
    future = make_head(config, "future", 2)
    for key, value in past.state_dict().items():
        torch.testing.assert_close(value, future.state_dict()[key], rtol=0, atol=0)
