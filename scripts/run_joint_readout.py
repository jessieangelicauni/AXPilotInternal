"""Letters and option contents trained together, read in the same single pass.

    python scripts/run_joint_readout.py run
    python scripts/run_joint_readout.py report
Models and the rule are in configs/joint_readout.json. `run` skips what is finished.
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

import run_confirm_content as confirm
import run_content_readout as content
import run_half_depth as half
import run_korean_student as student
import run_two_way as study

CONFIG = json.loads((half.ROOT / "configs/joint_readout.json").read_text())


def tables(model, head, rows, device):
    """Letter scores and content scores of one pass. `head` holds the fixed letter rows and the learned vector."""
    letters, vector = head
    length = torch.tensor([len(r) for r in rows], device=device)
    ids = torch.zeros(len(rows), int(length.max()), dtype=torch.long, device=device)
    ends = torch.zeros(len(rows), 4, dtype=torch.long, device=device)
    missing = torch.ones(len(rows), 4, dtype=torch.bool, device=device)
    for j, r in enumerate(rows):
        ids[j, :len(r)] = torch.tensor(list(r), device=device)
        ends[j, :len(r.ends)] = torch.tensor(r.ends, device=device)
        missing[j, :len(r.ends)] = False
    mask = (torch.arange(ids.shape[1], device=device)[None] < length[:, None]).long()
    hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    line = torch.arange(len(rows), device=device)
    return (hidden[line, length - 1].float() @ letters.T,
            (hidden[line[:, None], ends].float() @ vector).masked_fill(missing, -1e4))


def run(a):
    for m in CONFIG["models"]:
        file = a.out / f"{m['size']}_{m['layers']}_s{a.seed}.json"
        if file.exists():
            continue
        torch.manual_seed(a.seed)
        student.encode, student.logits = confirm.PLAIN  # The data filter must stay the one of the single runs.
        model, tokenizer, letters = confirm.load(m, a, a.device)
        data, screen = study.load_data(tokenizer)
        if a.limit:
            data, screen = (v[::max(1, len(v) // a.limit)] for v in (data, screen))
        params, _ = student.base.add_lora(model)
        if m["family"] == "qwen3.5":
            study.prepare(model, "attention")
        else:
            model.gradient_checkpointing_enable({"use_reentrant": False})
        vector = torch.nn.Parameter(torch.zeros(model.config.get_text_config().hidden_size, device=a.device))
        head = letters, vector
        student.encode, student.logits = content.encode, tables
        print(f"{file.stem}: {len(data)} training, {len(screen)} screen questions", flush=True)
        training = student.train(model, head, tokenizer, data, "label", a.seed, {}, a.device, [*params, vector], a.max_steps)
        torch.cuda.empty_cache()
        scores = {}
        for k, name in enumerate(("letter", "content")):  # Two scoring runs only because the scorer keeps one table.
            student.logits = lambda *x, k=k: tables(*x)[k]
            scores[name] = student.score(model, head, tokenizer, screen, a.device, 16)
        file.write_text(json.dumps({**{k: [x[k] for x in screen] for k in ("id", "task", "answer")},
                                    **scores, "training": training}))
        print(f"wrote {file}", flush=True)
        del model, head, params, vector
        gc.collect()
        torch.cuda.empty_cache()


def total(one, two):
    """Sum of the log-probabilities of two score lists with the same questions and option orders."""
    log = lambda o: np.array(o) - np.logaddexp.reduce(o)
    return [[(log(x) + log(y)).tolist() for x, y in zip(u, v)] for u, v in zip(one, two)]


def report(a):
    passed, worse = 0, False
    for m in CONFIG["models"]:
        name = f"{m['size']}/{m['layers']}"
        d = json.loads((a.out / f"{m['size']}_{m['layers']}_s{a.seed}.json").read_text())
        single = {}
        for readout in ("letter", "content"):
            if readout in m:
                e = json.loads((half.ROOT / "runs" / m[readout]).read_text())
                assert e["id"] == d["id"]
                single[readout] = e["logits"]
        runs = {f"alone {k}": v for k, v in single.items()}
        if len(single) == 2:
            runs["two models, sum"] = total(*single.values())
        runs |= {"joint letter": d["letter"], "joint content": d["content"], "joint sum": total(d["letter"], d["content"])}
        groups = [np.flatnonzero(np.array(d["task"]) == t) for t in study.TASKS]
        rng = np.random.default_rng(0)
        draws = [g[rng.integers(0, len(g), (10000, len(g)))] for g in groups]
        right, level = {}, {}
        for k, z in runs.items():
            right[k] = 100 * np.array([np.mean([int(np.argmax(o)) == y for o in v]) for v, y in zip(z, d["answer"])])
            by = [right[k][g].mean() for g in groups]
            level[k] = np.mean(by)
            print(f"{name:8s} {k:16s} {level[k]:.1f} | " + " ".join(f"{t} {v:.1f}" for t, v in zip(study.TASKS, by)))
        best = max((k for k in runs if k.startswith("alone")), key=level.get)
        gap = right["joint sum"] - right[best]
        low, high = np.percentile(np.mean([gap[x].mean(1) for x in draws], 0), [2.5, 97.5])
        mean = np.mean([gap[g].mean() for g in groups])
        passed += mean >= 1.5 and low > 0
        worse |= mean < -0.5
        print(f"  joint sum minus {best}: {mean:+.1f} ({low:+.1f} to {high:+.1f}) | last loss "
              f"{np.mean(d['training']['losses'][-100:]):.3f} | {d['training']['seconds']:.0f} s")
    print(f"{passed} of {len(CONFIG['models'])} models gain:", "PASSED" if passed >= 3 and not worse else "FAILED")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=half.ROOT / "runs/joint_readout")
    p.add_argument("--models", type=Path, default=half.ROOT / "runs/cut_models")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"run": run, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
