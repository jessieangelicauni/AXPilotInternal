"""Exact-length workload construction and synchronized forward timing."""

import time
import torch


# Membuat beban token dengan panjang tepat untuk menguji biaya model, bukan akurasi bahasa.
def make_probe_batch(model, length, batch_size=1, choices=3):
    if type(length) is not int or not 2 <= length <= model.config.max_length:
        raise ValueError("length must fit the model prompt limit")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive")
    if type(choices) is not int or not 2 <= choices <= min(
        26, model.config.vocab_size - 2
    ):
        raise ValueError("invalid choice count")
    device = next(model.parameters()).device
    token = 1 if model.config.pad_token_id != 1 else 2
    return dict(
        input_ids=torch.full(
            (batch_size, length), token, dtype=torch.long, device=device
        ),
        segment_ids=torch.ones(batch_size, length, dtype=torch.long, device=device),
        attention_mask=torch.ones(batch_size, length, dtype=torch.bool, device=device),
        candidate_mask=torch.ones(batch_size, choices, dtype=torch.bool, device=device),
        label_ids=torch.arange(2, choices + 2, device=device),
    )


# Menunggu GPU menyelesaikan pekerjaan agar waktu tidak hanya mengukur pengiriman perintah.
def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# Mengukur forward lengkap setelah warm-up tanpa tokenisasi, transfer input, atau backward.
def measure_inference(model, batch, *, warmup=5, repeats=20):
    if type(warmup) is not int or warmup < 1:
        raise ValueError("warmup must be positive")
    if type(repeats) is not int or repeats < 2:
        raise ValueError("repeats must be at least two")
    device = batch["input_ids"].device
    if any(value.device != device for value in batch.values()):
        raise ValueError("batch devices must agree")
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    times = []
    try:
        with torch.inference_mode():
            for _ in range(warmup):
                model(**batch)
            synchronize(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            for _ in range(repeats):
                synchronize(device)
                start = time.perf_counter()
                output = model(**batch)
                synchronize(device)
                times.append((time.perf_counter() - start) * 1000)
                if not torch.isfinite(output.logits).all():
                    raise FloatingPointError("inference produced nonfinite logits")
        values = torch.tensor(times, dtype=torch.float64)
        report = dict(
            warmup=warmup,
            repeats=repeats,
            batch_size=batch["input_ids"].shape[0],
            prompt_length=batch["input_ids"].shape[1],
            mean_ms=float(values.mean()),
            median_ms=float(torch.quantile(values, 0.5)),
            p95_ms=float(torch.quantile(values, 0.95)),
            examples_per_second=batch["input_ids"].shape[0]
            * 1000
            / float(values.mean()),
            device=str(device),
            scope="one full model forward, including validation; excludes tokenization, transfer, loading, and backward",
        )
        if device.type == "cuda":
            report.update(
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            )
        return report
    finally:
        for module, training in modes:
            module.training = training
