"""Letter and content readouts on whole models, to set beside the cut ones.

    python scripts/run_depth_contrast.py run
    python scripts/run_depth_contrast.py report
Models and the rule are in configs/depth_contrast.json. Files are kept beside those of run_confirm_content.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import run_confirm_content as confirm

CONFIG = json.loads((confirm.half.ROOT / "configs/depth_contrast.json").read_text())
SEEDS, TASKS = confirm.CONFIG["seeds"], confirm.study.TASKS


def report(a):
    names = sorted({n for cut, whole, _ in CONFIG["contrasts"] for n in (cut, whole)})
    files = {(n, r, s): a.out / f"{n}_{r}_s{s}.json" for n in names for r in ("letter", "content") for s in SEEDS}
    missing = [f.name for f in files.values() if not f.exists()]
    if missing:
        raise SystemExit("not finished, nothing is opened: " + ", ".join(missing))
    right, ids = {}, None
    for key, file in files.items():
        d = json.loads(file.read_text())
        assert ids in (None, d["id"]), "the test questions differ between models"
        ids, task = d["id"], np.array(d["task"])
        right[key] = np.array([100 * np.mean([int(np.argmax(o)) == y for o in v]) for v, y in zip(d["logits"], d["answer"])])
    groups = [np.flatnonzero(task == t) for t in TASKS]
    rng = np.random.default_rng(0)
    draws = [g[rng.integers(0, len(g), (10000, len(g)))] for g in groups]
    level = lambda v: float(np.mean([v[g].mean() for g in groups]))

    def show(label, by):
        v = np.mean(by, 0)
        low, high = np.percentile(np.mean([v[d].mean(1) for d in draws], 0), [2.5, 97.5])
        print(f"{label}: {level(v):+.1f} ({low:+.1f} to {high:+.1f}), seeds " + " ".join(f"{level(b):+.1f}" for b in by))
        return level(v) >= 10 and low > 0 and min(level(b) for b in by) > 0

    lead = {n: [right[n, "content", s] - right[n, "letter", s] for s in SEEDS] for n in names}
    for n in names:
        for r in ("letter", "content"):
            print(f"{n}_{r}: " + " ".join(f"{level(right[n, r, s]):.1f}" for s in SEEDS))
        show(f"{n} content minus letter", lead[n])
    held = [show(f"{cut} against {whole} ({why})", [x - y for x, y in zip(lead[cut], lead[whole])])
            for cut, whole, why in CONFIG["contrasts"]]
    print("passes" if all(held) else f"fails, contrasts that hold: {held}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=confirm.half.ROOT / "runs/confirm_content")
    p.add_argument("--models", type=Path, default=confirm.half.ROOT / "runs/cut_models")
    a = p.parse_args()
    if a.command == "report":
        return report(a)
    a.out.mkdir(parents=True, exist_ok=True)
    a.families = ["qwen3", "qwen3.5"]
    confirm.CONFIG["models"] = CONFIG["models"]
    confirm.run(a)


if __name__ == "__main__":
    main()
