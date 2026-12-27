"""Do cut models fail with letters only because of a fixed output layer or short training?

    python scripts/run_letter_controls.py run
    python scripts/run_letter_controls.py report
Arms and the rule are in configs/letter_controls.json. `run` skips what is finished.
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

import run_half_depth as half
import run_korean_student as student
import run_size_and_cut as cuts
import run_two_way as study

CONFIG = json.loads((half.ROOT / "configs/letter_controls.json").read_text())


def run(a):
    plain = student.logits  # study.prepare replaces it for the Qwen3.5 arms.
    for arm in CONFIG["arms"]:
        file = a.out / f"{arm['name']}_s{a.seed}.json"
        if file.exists():
            continue
        torch.manual_seed(a.seed)
        student.logits, first = plain, arm["family"] == "qwen3"
        model, tokenizer, head = (half.load_cut(arm["size"], arm["layers"], a.models, a.device) if first
                                  else cuts.load_cut(arm["size"], arm["layers"], a.device))
        data, screen = study.load_data(tokenizer)
        student.CONFIG["epochs"] = arm["epochs"]  # After load_data, which sets its own number.
        if a.limit:
            data, screen = (v[::max(1, len(v) // a.limit)] for v in (data, screen))
        params, _ = student.base.add_lora(model)
        if first:
            model.gradient_checkpointing_enable({"use_reentrant": False})
        else:
            study.prepare(model, "attention")
        if arm["head"] == "trained":
            head = torch.nn.Parameter(head.clone())
            params = [*params, head]
        print(f"{arm['name']}: {len(data)} training, {len(screen)} screen questions", flush=True)
        training = student.train(model, head, tokenizer, data, "label", a.seed, {}, a.device, params, a.max_steps)
        torch.cuda.empty_cache()
        z = student.score(model, head, tokenizer, screen, a.device, 16)
        file.write_text(json.dumps({**{k: [x[k] for x in screen] for k in ("id", "task", "answer")},
                                    "logits": z, "training": training}))
        print(f"wrote {file}", flush=True)
        del model, head, params
        gc.collect()
        torch.cuda.empty_cache()


def report(a):
    def load(file):
        d = json.loads(file.read_text())
        return d, np.array([np.mean([int(np.argmax(o)) == y for o in v]) for v, y in zip(d["logits"], d["answer"])])

    for name, (content, letter) in CONFIG["compare"].items():
        file = a.out / f"{name}_s{a.seed}.json"
        if not file.exists():
            print(f"{name}: not trained")
            continue
        d, right = load(file)
        groups = [np.flatnonzero(np.array(d["task"]) == t) for t in study.TASKS]
        rng = np.random.default_rng(0)
        draws = [g[rng.integers(0, len(g), (10000, len(g)))] for g in groups]
        by = [100 * right[g].mean() for g in groups]
        print(f"{name}: {np.mean(by):.1f} | " + " ".join(f"{t} {v:.1f}" for t, v in zip(study.TASKS, by))
              + f" | last loss {np.mean(d['training']['losses'][-100:]):.3f} | {d['training']['seconds']:.0f} s")
        for label, other in (("content", content), ("letter", letter)):
            e, rival = load(half.ROOT / "runs" / other)
            assert e["id"] == d["id"]
            gap = 100 * (rival - right)
            low, high = np.percentile(np.mean([gap[x].mean(1) for x in draws], 0), [2.5, 97.5])
            print(f"  {label} {np.mean([100 * rival[g].mean() for g in groups]):.1f}, minus this control "
                  f"{np.mean([gap[g].mean() for g in groups]):+.1f} ({low:+.1f} to {high:+.1f})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=half.ROOT / "runs/letter_controls")
    p.add_argument("--models", type=Path, default=half.ROOT / "runs/cut_models")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"run": run, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
