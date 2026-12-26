"""Inference latency and memory of the reading directions in run_two_way.py, same questions for every arm.

    python scripts/measure_latency.py --arm two_way
Weights do not change the amount of work, so untrained LoRA layers are used; the gate is set to a nonzero value.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import run_korean_student as student
import run_two_way as study
from measure_depth_latency import use_fast_kernels


@torch.inference_mode()
def measure(model, head, rows, device, batch, repeats=3):
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    groups = [rows[s:s + batch] for s in range(0, len(rows) - batch + 1, batch)]
    for group in groups[:10]:
        student.logits(model, head, group, device).cpu()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    passes = []
    for _ in range(repeats):
        times = []
        for group in groups:
            sync()
            start = time.perf_counter()
            student.logits(model, head, group, device).cpu()
            times.append(1000 * (time.perf_counter() - start))
        passes.append(times)
    times = np.median(passes, 0)
    return {"batch": batch, "median_ms": round(float(np.median(times)), 2), "p95_ms": round(float(np.percentile(times, 95)), 2),
            "questions_per_second": round(1000 * batch * len(times) / float(times.sum()), 1),
            "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=list(study.CONFIG["arms"]), required=True)
    p.add_argument("--model", default=study.CONFIG["model"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--questions", type=int, default=320)
    p.add_argument("--out", type=Path, default=study.ROOT / "runs/two_way_latency")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    model, tokenizer, head = student.load_model(a.model, a.device)
    _, screen = study.load_data(tokenizer)
    screen = screen[::max(1, len(screen) // a.questions)][:a.questions]
    student.base.add_lora(model)
    reverse = study.prepare(model, a.arm)
    if a.arm == "two_way":
        reverse.to(a.device).gate.data.fill_(0.001)
    model.eval()
    if a.device == "cuda":
        use_fast_kernels(model)
    rows = [student.encode(tokenizer, x["text"], x["ask"], x["options"]) for x in screen]
    rows.sort(key=len)
    result = {"arm": a.arm, "questions": len(rows), "mean_tokens": round(float(np.mean([len(r) for r in rows])), 1),
              "runs": [measure(model, head, rows, a.device, b) for b in (1, 16)]}
    print(json.dumps(result))
    (a.out / f"{a.arm}.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
