"""Can the best model size and cut layer for a latency budget be picked before training?

    python scripts/run_size_and_cut.py latency
    python scripts/run_size_and_cut.py train
    python scripts/run_size_and_cut.py report --probe probe.json
Configurations and the rule are in configs/size_and_cut.json. `train` skips what is finished.
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

import measure_depth_latency as timing
import run_korean_student as student
import run_two_way as study

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/size_and_cut.json").read_text())
PAIRS = [(size, layers) for size, cuts in CONFIG["configurations"].items() for layers in cuts]
SOURCE = {"0.8B": "Qwen/Qwen3.5-0.8B", "2B": str(ROOT / "runs/cut_models/mid"), "4B": str(ROOT / "runs/cut_models/wide_cut")}
RESULTS = ROOT / CONFIG["results"]
WEIGHTS = {"0.8B": 20.75, "2B": 57.22, "4B": 111.56}  # Million per layer.


def load_cut(size, layers, device):
    model, tokenizer, head = student.load_model(SOURCE[size], "cpu")
    model.model.layers = model.model.layers[:layers]
    text = model.config.get_text_config()
    text.num_hidden_layers, text.layer_types = layers, text.layer_types[:layers]
    gc.collect()
    return model.to(device), tokenizer, head.to(device)


def latency(a):
    results = {}
    for size, layers in PAIRS:
        model = timing.build(f"Qwen/Qwen3.5-{size}", layers, a.device)
        results[f"{size}/{layers}"] = [timing.measure(model, b, n, a.device, a.runs) for b, n in ((1, 100), (1, 300), (16, 100))]
        print(size, layers, json.dumps(results[f"{size}/{layers}"]), flush=True)
        del model
        torch.cuda.empty_cache()
    (a.out / "latency.json").write_text(json.dumps(results, indent=1))


def train(a):
    RESULTS.mkdir(parents=True, exist_ok=True)
    for size, layers in PAIRS:
        name = f"{size}/{layers}"
        file = RESULTS / f"{size}_{layers}_s0.json"
        if name in CONFIG["already_trained"] or file.exists():
            continue
        torch.manual_seed(0)
        model, tokenizer, head = load_cut(size, layers, a.device)
        data, screen = study.load_data(tokenizer)
        student.CONFIG["epochs"] = CONFIG["epochs"]  # After load_data, which sets its own number.
        if a.limit:
            data, screen = (v[::max(1, len(v) // a.limit)] for v in (data, screen))
        params, _ = student.base.add_lora(model)
        study.prepare(model, "attention")
        print(f"{name}: {len(data)} training, {len(screen)} screen questions", flush=True)
        training = student.train(model, head, tokenizer, data, "label", 0, {}, a.device, params, a.max_steps)
        z = student.score(model, head, tokenizer, screen, a.device, 16)
        file.write_text(json.dumps({**{k: [x[k] for x in screen] for k in ("id", "task", "answer")},
                                    "logits": z, "training": training}))
        print(f"wrote {file}", flush=True)
        del model, head, params
        gc.collect()
        torch.cuda.empty_cache()


def rank(v):
    return np.argsort(np.argsort(v)).astype(float)


def report(a):
    times = {k: v[0]["median_ms"] for k, v in json.loads((a.out / "latency.json").read_text()).items()}
    probe = json.loads(a.probe.read_text())
    names, truth, ids = [f"{s}/{n}" for s, n in PAIRS], [], None
    for size, layers in PAIRS:
        name = f"{size}/{layers}"
        d = json.loads((ROOT / CONFIG["already_trained"][name] if name in CONFIG["already_trained"]
                        else RESULTS / f"{size}_{layers}_s0.json").read_text())
        ids = ids or d["id"]
        assert d["id"] == ids
        right = np.array([np.mean([int(np.argmax(o)) == y for o in v]) for v, y in zip(d["logits"], d["answer"])])
        task = np.array(d["task"])
        by = {t: 100 * right[task == t].mean() for t in study.TASKS}
        truth.append(np.mean([v for t, v in by.items() if t != "kmmlu"]))
        print(f"{name:8s} {times[name]:5.1f} ms | four tasks {truth[-1]:.1f} | all five {np.mean(list(by.values())):.1f} | "
              + " ".join(f"{t} {v:.1f}" for t, v in by.items()))
    truth, cost = np.array(truth), np.array([times[n] for n in names])
    score = {"probe": np.array([probe["best"][n] for n in names]), "probe_at_cut": np.array([probe["at_cut"][n] for n in names]),
             "parameters": np.array([WEIGHTS[s] * n for s, n in PAIRS]), "latency": cost}
    for name, v in score.items():
        lost = []
        for budget in CONFIG["rule"]["budgets_ms"]:
            fits = np.flatnonzero(cost <= budget)
            pick = fits[np.argmax(v[fits])]
            lost.append(truth[fits].max() - truth[pick])
            print(f"  {name} at {budget} ms picks {names[pick]}, loses {lost[-1]:.1f} points")
        print(f"{name}: Spearman {np.corrcoef(rank(v), rank(truth))[0, 1]:.2f}, mean loss {np.mean(lost):.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["latency", "train", "report"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=ROOT / "runs/size_and_cut")
    p.add_argument("--probe", type=Path, default=ROOT / "runs/size_and_cut/probe.json")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"latency": latency, "train": train, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
