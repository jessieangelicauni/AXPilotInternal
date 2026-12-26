"""Extra comparison: one training epoch instead of two for the three models of configs/depth_cut.json.

    python scripts/run_one_epoch.py run
    python scripts/run_one_epoch.py report
Everything else is unchanged, but the learning-rate schedule is spread over the shorter run. This is not part of
the rule in configs/size_and_cut.json. An accuracy drop of at most 1 point for all three counts as "about the same".
"""
import argparse
import gc
import json

import numpy as np
import torch

import run_korean_student as student
import run_size_and_cut as cuts
import run_two_way as study

PAIRS = [("0.8B", 24), ("2B", 24), ("4B", 16)]
TWO = {"0.8B": "runs/two_way/attention_s0.json", "2B": "runs/depth_cut/mid_s0.json", "4B": "runs/depth_cut/wide_cut_s0.json"}


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    for size, layers in PAIRS:
        file = a.out / f"{size}_{layers}_s0.json"
        if file.exists():
            continue
        torch.manual_seed(0)
        model, tokenizer, head = cuts.load_cut(size, layers, a.device)
        data, screen = study.load_data(tokenizer)
        if a.limit:
            data, screen = (v[::max(1, len(v) // a.limit)] for v in (data, screen))
        student.CONFIG["epochs"] = 1  # load_data has just set the two epochs of configs/two_way.json.
        params, _ = student.base.add_lora(model)
        study.prepare(model, "attention")
        print(f"{size}/{layers}: {len(data)} training, {len(screen)} screen questions, one epoch", flush=True)
        training = student.train(model, head, tokenizer, data, "label", 0, {}, a.device, params, a.max_steps)
        z = student.score(model, head, tokenizer, screen, a.device, 16)
        file.write_text(json.dumps({**{k: [x[k] for x in screen] for k in ("id", "task", "answer")},
                                    "logits": z, "training": training}))
        print(f"wrote {file}", flush=True)
        del model, head, params
        gc.collect()
        torch.cuda.empty_cache()


def right(d):
    return np.array([np.mean([int(np.argmax(o)) == y for o in v]) for v, y in zip(d["logits"], d["answer"])])


def report(a):
    rng = np.random.default_rng(0)
    for size, layers in PAIRS:
        two = json.loads((cuts.ROOT / TWO[size]).read_text())
        one = json.loads((a.out / f"{size}_{layers}_s0.json").read_text())
        assert one["id"] == two["id"]
        groups = [np.flatnonzero(np.array(one["task"]) == t) for t in study.TASKS]
        r1, r2 = right(one), right(two)
        change = r1 - r2
        draws = np.mean([change[rng.choice(g, (10000, len(g)))].mean(1) for g in groups], 0)
        low, high = 100 * np.percentile(draws, [2.5, 97.5])
        m1, m2 = (100 * np.mean([r[g].mean() for g in groups]) for r in (r1, r2))
        print(f"{size}/{layers}: one epoch {m1:.1f} ({one['training']['seconds']:.0f} s), two epochs {m2:.1f} "
              f"({two['training']['seconds']:.0f} s), change {m1 - m2:+.1f} ({low:+.1f} to {high:+.1f}) | "
              + " ".join(f"{t} {100 * change[g].mean():+.1f}" for t, g in zip(study.TASKS, groups)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=cuts.Path, default=cuts.ROOT / "runs/one_epoch")
    a = p.parse_args()
    {"run": run, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
