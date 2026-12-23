import copy
import json
import pytest
import torch
from transformers import Qwen3Model
from test_qwen import choice_tokenizer, small_qwen_config
from korean_decision import empirical
from korean_decision.qwen import QwenBackbone, config_from_qwen
from korean_decision.training import Trainer, TrainConfig, load_checkpoint
from korean_decision.records import manifest


# Menyiapkan dua split kecil tanpa bobot unduhan atau data test.
@pytest.fixture
def small_parts():
    return {
        split: [
            dict(
                id=f"{split}{i}",
                group_id=f"{split}{i}",
                source="unit",
                split=split,
                state=f"{split} hello {i}",
                question="good?",
                options=["yes", "no"],
                target=i % 2,
            )
            for i in range(4)
        ]
        for split in ["train", "selection"]
    }


# Memastikan cache final-vector dapat dilanjutkan tanpa memuat model dan menolak manipulasi isi.
def test_compact_cache_resume_and_integrity(
    tmp_path, monkeypatch, choice_tokenizer, small_parts
):
    backbone = Qwen3Model(small_qwen_config())
    encoder = QwenBackbone(backbone, config_from_qwen(backbone.config, 256))
    monkeypatch.setattr(
        empirical, "load_qwen3", lambda **kwargs: (encoder, choice_tokenizer)
    )
    first = empirical.build_cache(tmp_path, small_parts, max_length=256, batch_size=2)
    index, table, weights = empirical.read_cache(tmp_path, small_parts)
    assert len(table) == 8 and weights.shape == (2, 16)
    monkeypatch.setattr(
        empirical,
        "load_qwen3",
        lambda **kwargs: pytest.fail("complete cache must not reload source"),
    )
    second = empirical.build_cache(tmp_path, small_parts, max_length=256, batch_size=2)
    assert first == second
    path = tmp_path / "train_000000.pt"
    chunk = torch.load(path, weights_only=True)
    chunk["features"][0, 0] += 1
    torch.save(chunk, path)
    with pytest.raises(ValueError, match="changed"):
        empirical.build_cache(tmp_path, small_parts, max_length=256, batch_size=2)
    with pytest.raises(ValueError, match="changed"):
        empirical.read_cache(tmp_path, small_parts)


# Memastikan head tetap memakai Trainer yang sama dan resume menghasilkan bobot identik.
def test_cached_head_exact_resume(tmp_path, small_parts):
    torch.manual_seed(42)
    config = config_from_qwen(small_qwen_config(), 256)
    weights = torch.randn(2, 16)
    table = {
        row["id"]: torch.randn(16) for rows in small_parts.values() for row in rows
    }
    reference = empirical.CachedHead(config, weights, "linear")
    initial = copy.deepcopy(reference.state_dict())

    # Membentuk batch hanya dari ID dan fitur agar target tidak masuk input.
    def make_batch(rows):
        return empirical.cached_batch(rows, table, 2)

    training = TrainConfig(
        epochs=2,
        batch_size=2,
        accumulation=1,
        learning_rate=0.001,
        patience=3,
        checkpoint_every=1,
        device="cpu",
        amp="none",
    )
    a = Trainer(
        reference,
        make_batch,
        small_parts["train"],
        small_parts["selection"],
        training,
        tmp_path / "a",
    )
    a.fit()
    second = empirical.CachedHead(config, weights, "linear")
    second.load_state_dict(initial)
    b = Trainer(
        second,
        make_batch,
        small_parts["train"],
        small_parts["selection"],
        training,
        tmp_path / "b",
    )
    assert b.fit(stop_after_steps=1)["status"] == "partial"
    assert b.fit(resume=tmp_path / "b/partial.pt")["status"] == "completed"
    for key, value in reference.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[key], rtol=0, atol=0)
    assert load_checkpoint(tmp_path / "b/best.pt")["data"] == manifest(small_parts)


# Memastikan semua head mulai dengan readout sama dan memiliki gradien finite.
@pytest.mark.parametrize("variant", ["linear", "adapter", "loreft"])
def test_head_readout_and_gradients(variant):
    config = config_from_qwen(small_qwen_config(), 256)
    weights = torch.randn(2, 16)
    values = torch.randn(3, 1, 16)
    mask = torch.ones(3, 2, dtype=torch.bool)
    model = empirical.CachedHead(config, weights, variant)
    output = model(values, mask)
    torch.testing.assert_close(
        output.logits,
        torch.nn.functional.linear(values[:, 0], weights),
        atol=2e-5,
        rtol=1e-5,
    )
    torch.nn.functional.cross_entropy(output.logits, torch.tensor([0, 1, 0])).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )


# Memeriksa macro-F1 pada kesalahan kelas yang tidak seimbang.
def test_macro_f1():
    result = empirical.score(
        [[2.0, 0.0], [2.0, 0.0], [2.0, 0.0], [0.0, 2.0]], [0, 0, 1, 1]
    )
    assert result["accuracy"] == 0.75
    assert result["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)


# Memastikan head yang direkonstruksi dari cache memberi skor sama melalui prompt baru.
def test_full_input_head_matches_cache(
    tmp_path, monkeypatch, choice_tokenizer, small_parts
):
    backbone = Qwen3Model(small_qwen_config())
    encoder = QwenBackbone(backbone, config_from_qwen(backbone.config, 256))
    monkeypatch.setattr(
        empirical, "load_qwen3", lambda **kwargs: (encoder, choice_tokenizer)
    )
    empirical.build_cache(tmp_path, small_parts, max_length=256, batch_size=2)
    index, table, weights = empirical.read_cache(tmp_path, small_parts)
    from korean_decision.qwen import QwenDecisionModel
    from korean_decision.prompts import tokenize_choices

    source = QwenDecisionModel(encoder, variant="baseline", lora_rank=0).eval()
    model = empirical.CachedHead(source.config, weights, "linear")
    with torch.no_grad():
        model.head.classifier.bias[0] += 0.2
    live = empirical.FullHead(source, model).eval()

    # Membentuk prompt lengkap untuk memeriksa bahwa profiler bukan lookup cache.
    def make_batch(rows):
        return tokenize_choices(
            choice_tokenizer,
            [r["state"] for r in rows],
            [r["question"] for r in rows],
            [r["options"] for r in rows],
            max_length=256,
        )

    rows = small_parts["selection"]
    profile = empirical.profile_inputs(live, make_batch, rows, warmup=1, repeats=2)
    assert profile["median_seconds"] > 0
    for item in profile["outputs"]:
        raw = [r for r in rows if r["id"] == item["id"]]
        expected = model(**empirical.cached_batch(raw, table, 2)).logits[0]
        torch.testing.assert_close(
            torch.tensor(item["logits"]), expected, atol=1e-5, rtol=1e-5
        )


# Menguji jalur driver nyata dari full-split fitting hingga calibration/test dan profiler.
def test_driver_head_fit_and_final_evaluation(
    tmp_path, monkeypatch, choice_tokenizer, small_parts
):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_efficiency_study as driver
    from korean_decision.qwen import QwenDecisionModel
    from korean_decision.prompts import tokenize_choices

    backbone = Qwen3Model(small_qwen_config()).eval()
    initial = copy.deepcopy(backbone.state_dict())

    # Membuat salinan sumber uji yang sama setiap kali loader dipanggil.
    def fake_load(**kwargs):
        source = Qwen3Model(small_qwen_config())
        source.load_state_dict(initial)
        return (
            QwenBackbone(source, config_from_qwen(source.config, 256)),
            choice_tokenizer,
        )

    monkeypatch.setattr(empirical, "load_qwen3", fake_load)
    fit_dir = tmp_path / "unit/fit_cache"
    empirical.build_cache(fit_dir, small_parts, max_length=256, batch_size=2)
    cache = empirical.read_cache(fit_dir, small_parts)
    selected = driver.train_trial(
        tmp_path, "unit", small_parts, "linear", 42, 0.0001, "cpu", cache
    )
    assert selected["status"] == "completed"
    final_parts = {
        split: [
            dict(
                row,
                id=f"{split}{i}",
                group_id=f"{split}{i}",
                split=split,
                state=f"{split} {i} hello",
            )
            for i, row in enumerate(small_parts["train"])
        ]
        for split in ["calibration", "test"]
    }
    empirical.build_cache(
        tmp_path / "unit/final_cache", final_parts, max_length=256, batch_size=2
    )
    final_cache = empirical.read_cache(tmp_path / "unit/final_cache", final_parts)

    # Memberi profiler model sumber kecil yang sama tanpa menyentuh bobot resmi.
    def fake_construct(settings, **kwargs):
        encoder, _ = fake_load()
        model = QwenDecisionModel(encoder, variant="baseline", lora_rank=0)

        # Tokenizer menerima teks dari setiap split, tanpa label target.
        def make_batch(rows):
            return tokenize_choices(
                choice_tokenizer,
                [r["state"] for r in rows],
                [r["question"] for r in rows],
                [r["options"] for r in rows],
                max_length=256,
            )

        return model, make_batch, TrainConfig(device="cpu", amp="none")

    monkeypatch.setattr(driver, "construct", fake_construct)
    result = driver.evaluate_selected(
        tmp_path, "unit", final_parts, "linear", selected, "cpu", cache, final_cache
    )
    assert result["test"]["raw"]["count"] == 4
    assert result["deployment_profile"]["repeats"] == 20
    assert result["temperature"] > 0
    assert result["checkpoint_sha256"] == selected["checkpoint_sha256"]
