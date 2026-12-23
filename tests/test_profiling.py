import pytest
import torch
from korean_decision.profiling import make_probe_batch, measure_inference
from test_qwen import small_model


# Memastikan probe benar-benar memakai panjang dan ukuran batch yang diminta.
def test_exact_probe_shape():
    model = small_model("future")
    batch = make_probe_batch(model, 128, batch_size=2)
    assert batch["input_ids"].shape == (2, 128)
    assert batch["attention_mask"].all()
    assert batch["candidate_mask"].shape == (2, 3)
    with pytest.raises(ValueError):
        make_probe_batch(model, 257)


# Memastikan pengukuran forward menghitung warm-up, mengembalikan mode, dan tidak membuat gradien.
def test_forward_timing_and_mode_restore():
    model = small_model("future")
    model.train()
    batch = make_probe_batch(model, 16)
    report = measure_inference(model, batch, warmup=1, repeats=2)
    assert report["mean_ms"] > 0
    assert report["prompt_length"] == 16
    assert report["repeats"] == 2
    assert model.training
    assert all(value.grad is None for value in model.parameters())
    assert "peak_reserved_bytes" not in report
    with pytest.raises(ValueError):
        measure_inference(model, batch, repeats=1)
