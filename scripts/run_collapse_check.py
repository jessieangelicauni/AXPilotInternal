"""Do the 4B models cut at 8 and 12 layers fail to learn under every training setting, or only under one?

    python scripts/run_collapse_check.py run
    python scripts/run_collapse_check.py report
    python scripts/run_collapse_check.py run --rivals 4B/8      (stage 2, only if the rule asks for it)
Settings and the rule are in configs/collapse_check.json. `run` skips what is finished.
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

import run_korean_student as student
import run_size_and_cut as cuts
import run_two_way as study

CHECK = json.loads((cuts.ROOT / "configs/collapse_check.json").read_text())


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    pairs = [tuple(p) for p in CHECK["configurations"]]
    if a.rivals:
        size, layers = CHECK["rivals"][a.rivals].split("/")
        pairs = [(size, int(layers))]
    for size, layers in pairs:
        for name, setting in CHECK["settings"].items():
            file = a.out / f"{size}_{layers}_{name}.json"
            if file.exists():
                continue
            torch.manual_seed(setting["seed"])
            model, tokenizer, head = cuts.load_cut(size, layers, a.device)
            data, screen = study.load_data(tokenizer)
            student.CONFIG["lr"] = setting["lr"]  # After load_data, which sets the usual one.
            if a.limit:
                data, screen = (v[::max(1, len(v) // a.limit)] for v in (data, screen))
            params, _ = student.base.add_lora(model)
            study.prepare(model, "attention")
            print(f"{size}/{layers} {name} {setting}: {len(data)} training, {len(screen)} screen questions", flush=True)
            training = student.train(model, head, tokenizer, data, "label", setting["seed"], {}, a.device, params, a.max_steps)
            z = student.score(model, head, tokenizer, screen, a.device, 16)
            file.write_text(json.dumps({**{k: [x[k] for x in screen] for k in ("id", "task", "answer")},
                                        "logits": z, "training": training, "setting": setting}))
            print(f"wrote {file}", flush=True)
            del model, head, params
            gc.collect()
            torch.cuda.empty_cache()


def accuracy(file):
    d = json.loads(file.read_text())
    right = np.array([np.mean([int(np.argmax(o)) == y for o in v]) for v, y in zip(d["logits"], d["answer"])])
    by = {t: 100 * right[np.array(d["task"]) == t].mean() for t in study.TASKS}
    return np.mean([v for t, v in by.items() if t != "kmmlu"]), by, np.mean(d["training"]["losses"][-100:])


def first(name):
    known = cuts.CONFIG["already_trained"]
    return cuts.ROOT / known[name] if name in known else cuts.RESULTS / f"{name.replace('/', '_')}_s0.json"


def ranks(v):
    v = np.asarray(v, float)
    return np.array([(v < x).sum() + ((v == x).sum() - 1) / 2 for x in v])


def report(a):
    names, best = [f"{s}/{n}" for s, n in cuts.PAIRS], {}
    for name in names:
        files = {"first": first(name), **{s: a.out / f"{name.replace('/', '_')}_{s}.json" for s in CHECK["settings"]}}
        scores = {s: accuracy(f) for s, f in files.items() if f.exists()}
        best[name] = max(v[0] for v in scores.values())
        if len(scores) > 1:
            for s, (mean, by, loss) in scores.items():
                print(f"{name} {s}: four tasks {mean:.1f}, last loss {loss:.3f} | " + " ".join(f"{t} {v:.1f}" for t, v in by.items()))
    for cut, rival in CHECK["rivals"].items():
        print(f"{cut} at its best {best[cut]:.1f}, {rival} {best[rival]:.1f}, difference {best[cut] - best[rival]:+.1f}")
    times = json.loads((cuts.ROOT / "runs/size_and_cut/latency.json").read_text())
    probe = json.loads((cuts.ROOT / "configs/size_and_cut_probe.json").read_text())["best"]
    truth = ranks([best[n] for n in names])
    for label, v in {"probe": [probe[n] for n in names], "parameters": [cuts.WEIGHTS[s] * n for s, n in cuts.PAIRS],
                     "latency": [times[n][0]["median_ms"] for n in names]}.items():
        print(f"{label}: Spearman {np.corrcoef(ranks(v), truth)[0, 1]:.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--rivals", choices=list(CHECK["rivals"]), help="stage 2: train the rival of this cut")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=cuts.ROOT / "runs/collapse_check")
    a = p.parse_args()
    {"run": run, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
