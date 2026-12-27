"""Why EXAONE learns little: whole or cut, with or without its start token.

    python scripts/run_exaone_check.py run
    python scripts/run_exaone_check.py report
Arms and the rule are in configs/exaone_check.json. `run` skips what is finished.
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

import run_confirm_content as confirm

content, student, study = confirm.content, confirm.student, confirm.study
CONFIG = json.loads((confirm.half.ROOT / "configs/exaone_check.json").read_text())


def with_start(encode, token):
    """The same prompt after the model's start token."""
    def f(*parts):
        plain = encode(*parts)
        row = content.Row([token, *plain])
        if hasattr(plain, "ends"):
            row.ends = [e + 1 for e in plain.ends]
        return row
    return f


def run(a):
    reference = AutoTokenizer.from_pretrained(confirm.REFERENCE)
    for name, arm in CONFIG["arms"].items():
        file = a.out / f"{name}.json"
        if file.exists():
            continue
        torch.manual_seed(CONFIG["seed"])
        student.encode, student.logits = confirm.PLAIN  # The data filter must be the same for every arm.
        model, tokenizer, head = confirm.load({"family": "korean", "name": CONFIG["name"], "layers": arm["layers"]}, a, a.device)
        data, screen = study.load_data(reference)
        if a.limit:
            data, screen = (v[::max(1, len(v) // a.limit)] for v in (data, screen))
        params, count = student.base.add_lora(model)
        model.gradient_checkpointing_enable({"use_reentrant": False})
        if arm["readout"] == "content":
            student.encode, student.logits = content.encode, content.logits
            head = torch.nn.Parameter(torch.zeros(model.config.hidden_size, device=a.device))
            params = [*params, head]
        if arm["start_token"]:
            student.encode = with_start(student.encode, tokenizer.bos_token_id)
        print(f"{name}: {len(data)} training, {len(screen)} questions, LoRA on {count} matrices", flush=True)
        training = student.train(model, head, tokenizer, data, "label", CONFIG["seed"], {}, a.device, params, a.max_steps)
        z = student.score(model, head, tokenizer, screen, a.device, 16)
        file.write_text(json.dumps({**{k: [x[k] for x in screen] for k in ("id", "task", "answer")},
                                    "logits": z, "training": training}))
        print(f"wrote {file}", flush=True)
        del model, head, params
        gc.collect()
        torch.cuda.empty_cache()


def report(a):
    right, task = {}, None
    for name in CONFIG["arms"]:
        d = json.loads((a.out / f"{name}.json").read_text())
        task = np.array(d["task"])
        right[name] = np.array([100 * np.mean([int(np.argmax(o)) == y for o in v]) for v, y in zip(d["logits"], d["answer"])])
    groups = [np.flatnonzero(task == t) for t in study.TASKS]
    rng = np.random.default_rng(0)
    draws = [g[rng.integers(0, len(g), (10000, len(g)))] for g in groups]
    level = lambda v: float(np.mean([v[g].mean() for g in groups]))
    for n, v in right.items():
        print(f"{n:18s} {level(v):.1f} | " + " ".join(f"{t} {v[g].mean():.1f}" for t, g in zip(study.TASKS, groups)))

    def cause(label, x, y):
        v = right[x] - right[y]
        low, high = np.percentile(np.mean([v[d].mean(1) for d in draws], 0), [2.5, 97.5])
        print(f"{label}: {x} minus {y} {level(v):+.1f} ({low:+.1f} to {high:+.1f}), {'a cause' if level(v) >= 5 and low > 0 else 'not shown'}")

    cause("missing start token", "cut_content_start", "cut_content")
    cause("cut too deep", "whole_letter", max(("cut_letter", "cut_content"), key=lambda n: level(right[n])))
    print("weak model or settings:", max(level(right["whole_letter"]), level(right["whole_content"])) < 62.9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=confirm.half.ROOT / "runs/exaone_check")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"run": run, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
