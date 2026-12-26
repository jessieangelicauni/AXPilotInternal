"""Latency of a full small hybrid model against wider ones cut early. Random weights: only the configs are downloaded.

    python scripts/measure_depth_latency.py
Refuses to run on the slow reference kernels, so the numbers belong to the fast ones.
"""
import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

ARMS = (("Qwen/Qwen3.5-0.8B", 24), ("Qwen/Qwen3.5-2B", 12), ("Qwen/Qwen3.5-2B", 16), ("Qwen/Qwen3.5-2B", 24),
        ("Qwen/Qwen3.5-4B", 12), ("Qwen/Qwen3.5-4B", 16))


class NoSlowKernels(logging.Handler):
    def emit(self, record):
        if "falling back to its reference" in record.getMessage():
            raise RuntimeError(record.getMessage())


def use_fast_kernels(model):
    """A model loaded for inference keeps the slow kernels until this call. Stops the run if they are used anyway."""
    logging.getLogger("transformers.integrations.hub_kernels").addHandler(NoSlowKernels())
    model.set_use_kernels(True)


def build(name, layers, device):
    config = AutoConfig.from_pretrained(Path(hf_hub_download(name, "config.json")).parent).get_text_config()
    config.layer_types, config.num_hidden_layers = config.layer_types[:layers], layers
    config.vocab_size = 1000  # The embedding is a lookup, so its size does not change the time.
    config.pad_token_id = None
    with torch.device(device):
        torch.set_default_dtype(torch.bfloat16)
        model = Qwen3_5TextModel(config).eval()
        torch.set_default_dtype(torch.float32)
    if device == "cuda":
        use_fast_kernels(model)
    return model


@torch.inference_mode()
def measure(model, batch, tokens, device, runs):
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    warm = min(10, runs)
    x, times = torch.randint(0, 1000, (batch, tokens), device=device), []
    for k in range(runs + warm):
        sync()
        start = time.perf_counter()
        model(input_ids=x, use_cache=False).last_hidden_state[:, -1].float().cpu()
        if k >= warm:
            times.append(1000 * (time.perf_counter() - start))
    return {"batch": batch, "tokens": tokens, "median_ms": round(float(np.median(times)), 2),
            "p95_ms": round(float(np.percentile(times, 95)), 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--arms", type=int, default=len(ARMS))
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "runs/depth_latency.json")
    a = p.parse_args()
    results = []
    # The first model is measured again at the end, to show drift from heat or power limits.
    for name, layers in (*ARMS[:a.arms], ARMS[0]):
        model = build(name, layers, a.device)
        rows = [measure(model, b, n, a.device, a.runs) for b, n in ((1, 100), (1, 300), (16, 100))]
        peak = round(torch.cuda.max_memory_allocated() / 2**20) if a.device == "cuda" else None
        results.append({"model": name, "layers": layers, "peak_mib": peak, "runs": rows})
        print(json.dumps(results[-1]), flush=True)
        del model
        if a.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
