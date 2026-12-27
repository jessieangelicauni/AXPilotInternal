"""The content readout on models of the Qwen3 family that are cut at half depth.

    python scripts/run_content_qwen3.py run
    python scripts/run_content_qwen3.py report     (needs the letter runs of run_half_depth.py)
The rule is in configs/content_readout_qwen3.json. `run` skips what is finished.
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

import run_content_readout as content
import run_half_depth as half
import run_korean_student as student
import run_two_way as study

CONFIG = json.loads((half.ROOT / "configs/content_readout_qwen3.json").read_text())


def run(a):
    letters = student.encode
    for size, layers in CONFIG["stage_1"][:a.first]:
        file = a.out / f"{size}_{layers}_s{a.seed}.json"
        if file.exists():
            continue
        torch.manual_seed(a.seed)
        student.encode = letters  # The data filter must stay the one of the letter runs.
        model, tokenizer, _ = half.load_cut(size, layers, a.models, a.device)
        data, screen = study.load_data(tokenizer)
        for x in screen[:200]:  # The prompt itself must not change.
            part = tokenizer, x["text"], x["ask"], x["options"]
            assert list(content.encode(*part)) == letters(*part)
        if a.limit:
            data, screen = (v[::max(1, len(v) // a.limit)] for v in (data, screen))
        params, _ = student.base.add_lora(model)
        # Saves memory by recomputing activations, as study.prepare does for the first family. Same result.
        model.gradient_checkpointing_enable({"use_reentrant": False})
        student.encode, student.logits = content.encode, content.logits
        head = torch.nn.Parameter(torch.zeros(model.config.hidden_size, device=a.device))
        print(f"content {size}/{layers}: {len(data)} training, {len(screen)} screen questions", flush=True)
        training = student.train(model, head, tokenizer, data, "label", a.seed, {}, a.device, [*params, head], a.max_steps)
        torch.cuda.empty_cache()
        z = student.score(model, head, tokenizer, screen, a.device, 16)
        file.write_text(json.dumps({**{k: [x[k] for x in screen] for k in ("id", "task", "answer")},
                                    "logits": z, "training": training}))
        print(f"wrote {file}", flush=True)
        del model, head, params
        gc.collect()
        torch.cuda.empty_cache()


def report(a):
    times = json.loads((a.letters / "latency.json").read_text())
    files = {f"letter {s}/{n}": a.letters / f"{s}_{n}_s{a.seed}.json" for s, n in half.PAIRS}
    files |= {f"content {s}/{n}": a.out / f"{s}_{n}_s{a.seed}.json" for s, n in CONFIG["stage_1"]}
    right, first = {}, None
    for name, file in files.items():
        if not file.exists():
            print(f"{name}: not trained")
            continue
        d = json.loads(file.read_text())
        first = first or d
        assert d["id"] == first["id"]
        right[name] = np.array([np.mean([int(np.argmax(o)) == y for o in v]) for v, y in zip(d["logits"], d["answer"])])
        groups = [np.flatnonzero(np.array(d["task"]) == t) for t in study.TASKS]
        by = [100 * right[name][g].mean() for g in groups]
        print(f"{name:16s} {times[name.split()[1]][0]['median_ms']:5.1f} ms | {np.mean(by):.1f} | "
              + " ".join(f"{t} {v:.1f}" for t, v in zip(study.TASKS, by))
              + f" | last loss {np.mean(d['training']['losses'][-100:]):.3f} | {d['training']['seconds']:.0f} s")
    rng = np.random.default_rng(0)
    draws = [g[rng.integers(0, len(g), (10000, len(g)))] for g in groups]
    for x, y in (("content 1.7B/14", "letter 1.7B/14"), ("content 1.7B/14", "letter 0.6B/28"), ("content 1.7B/14", "content 0.6B/28"),
                 ("content 4B/18", "letter 4B/18"), ("content 4B/18", "letter 1.7B/28"), ("content 0.6B/28", "letter 0.6B/28")):
        if x in right and y in right:
            gap = 100 * (right[x] - right[y])
            low, high = np.percentile(np.mean([gap[d].mean(1) for d in draws], 0), [2.5, 97.5])
            print(f"{x} minus {y}: {np.mean([gap[g].mean() for g in groups]):+.1f} ({low:+.1f} to {high:+.1f})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--first", type=int, help="run only the first models of the list")
    p.add_argument("--out", type=Path, default=half.ROOT / "runs/content_qwen3")
    p.add_argument("--letters", type=Path, default=half.ROOT / "runs/half_depth")
    p.add_argument("--models", type=Path, default=half.ROOT / "runs/cut_models")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"run": run, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
