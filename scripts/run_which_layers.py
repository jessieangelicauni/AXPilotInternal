"""Qwen3-1.7B with 14 of 28 layers, with other layers kept than the first 14.

    python scripts/run_which_layers.py influence   # already done, its result is fixed in the config
    python scripts/run_which_layers.py run
    python scripts/run_which_layers.py report
The rule is in configs/which_layers.json. `run` skips what is finished.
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
CONFIG = json.loads((confirm.half.ROOT / "configs/which_layers.json").read_text())


def load(kept, device):
    model, tokenizer, head = student.load_model(confirm.half.MODELS[CONFIG["size"]]["name"], "cpu")
    if kept:
        types = model.config.layer_types
        model.model.layers = torch.nn.ModuleList([model.model.layers[i] for i in kept])
        model.config.num_hidden_layers, model.config.layer_types = len(kept), [types[i] for i in kept]
        gc.collect()
    return model.to(device), tokenizer, head.to(device)


def training_items(reference):
    """The training questions of the confirmation study, and its closed test."""
    data, _ = study.load_data(reference)
    test = confirm.test_items(reference)
    text = lambda x: "|".join([x["text"], x["ask"], *x["options"]])
    seen = {text(x) for x in test}
    return [x for x in data if text(x) not in seen], test


@torch.no_grad()
def influence(a):
    """1 minus the mean cosine between the input and the output of every layer."""
    model, tokenizer, _ = load(None, a.device)
    data, _ = training_items(tokenizer)
    n = CONFIG["influence"]["questions"]
    data = [data[i] for i in np.linspace(0, len(data) - 1, n).astype(int)]
    total, count = torch.zeros(len(model.model.layers), dtype=torch.float64), 0

    def hook(i):
        def f(_, args, kwargs, out):
            x, y = (args[0] if args else kwargs["hidden_states"]), (out[0] if isinstance(out, tuple) else out)
            total[i] += torch.cosine_similarity(x.float(), y.float(), dim=-1).sum().item()
        return f

    for i, layer in enumerate(model.model.layers):
        layer.register_forward_hook(hook(i), with_kwargs=True)
    for x in data:
        ids = torch.tensor([student.encode(tokenizer, x["text"], x["ask"], x["options"])], device=a.device)
        model.model(input_ids=ids, use_cache=False)
        count += ids.shape[1]
    value = (1 - total / count).tolist()
    keep = sorted(sorted(range(len(value)), key=lambda i: -value[i])[:len(CONFIG["kept"]["last"])])
    print(json.dumps({"influence": [round(v, 4) for v in value], "kept": keep}))


def run(a):
    reference = AutoTokenizer.from_pretrained(confirm.REFERENCE)
    for seed in CONFIG["seeds"]:
        for name, kept in CONFIG["kept"].items():
            for readout in CONFIG["readouts"]:
                file = a.out / f"{name}_{readout}_s{seed}.json"
                if file.exists():
                    continue
                torch.manual_seed(seed)
                student.encode, student.logits = confirm.PLAIN  # The data filter must be the same for every arm.
                model, tokenizer, head = load(kept, a.device)
                data, test = training_items(reference)
                if a.limit:
                    data, test = (v[::max(1, len(v) // a.limit)] for v in (data, test))
                params, count = student.base.add_lora(model)
                model.gradient_checkpointing_enable({"use_reentrant": False})
                if readout == "content":
                    student.encode, student.logits = content.encode, content.logits
                    head = torch.nn.Parameter(torch.zeros(model.config.hidden_size, device=a.device))
                    params = [*params, head]
                print(f"{file.stem}: layers {kept}, {len(data)} training, {len(test)} test questions, LoRA on {count} matrices", flush=True)
                training = student.train(model, head, tokenizer, data, "label", seed, {}, a.device, params, a.max_steps)
                torch.cuda.empty_cache()
                z = student.score(model, head, tokenizer, test, a.device, 16)
                file.write_text(json.dumps({**{k: [x[k] for x in test] for k in ("id", "task", "answer")},
                                            "logits": z, "training": training}))
                print(f"wrote {file}", flush=True)
                del model, head, params
                gc.collect()
                torch.cuda.empty_cache()


def report(a):
    files = {f"{n}_{r}": [a.out / f"{n}_{r}_s{s}.json" for s in CONFIG["seeds"]] for n in CONFIG["kept"] for r in CONFIG["readouts"]}
    files |= {f"top_{r}": [a.known / f"qwen3_1.7B_14_{r}_s{s}.json" for s in CONFIG["seeds"]] for r in CONFIG["readouts"]}
    missing = [str(f) for v in files.values() for f in v if not f.exists()]
    if missing:
        raise SystemExit("not finished, nothing is opened: " + ", ".join(missing))
    right, order = {}, None
    for name, runs in files.items():
        right[name] = []
        for file in runs:
            d = json.loads(file.read_text())
            assert order is None or d["id"] == order, "the test questions differ"
            order, task = d["id"], np.array(d["task"])
            right[name].append(100 * np.array([np.mean([int(np.argmax(o)) == y for o in v]) for v, y in zip(d["logits"], d["answer"])]))
    groups = [np.flatnonzero(task == t) for t in study.TASKS]
    rng = np.random.default_rng(0)
    draws = [g[rng.integers(0, len(g), (10000, len(g)))] for g in groups]
    level = lambda v: float(np.mean([v[g].mean() for g in groups]))

    def gap(x, y):
        by = [p - q for p, q in zip(right[x], right[y])]
        v = np.mean(by, 0)
        low, high = np.percentile(np.mean([v[d].mean(1) for d in draws], 0), [2.5, 97.5])
        print(f"{x} minus {y}: {level(v):+.1f} ({low:+.1f} to {high:+.1f}), seeds " + " ".join(f"{level(b):+.1f}" for b in by))
        return level(v) >= 3 and low > 0 and min(level(b) for b in by) > 0

    for n, v in right.items():
        print(f"{n:16s} {level(np.mean(v, 0)):.1f} | seeds " + " ".join(f"{level(s):.1f}" for s in v)
              + " | " + " ".join(f"{t} {np.mean(v, 0)[g].mean():.1f}" for t, g in zip(study.TASKS, groups)))
    for n in ("top", *CONFIG["kept"]):
        print("  repair", "holds" if gap(f"{n}_content", f"{n}_letter") else "fails",
              "| letters", "fail" if level(np.mean(right[f"{n}_letter"], 0)) < 50 else "do not fail")
    for n in CONFIG["kept"]:
        gap(f"{n}_content", "top_content")
        gap(f"{n}_letter", "top_content")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["influence", "run", "report"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=confirm.half.ROOT / "runs/which_layers")
    p.add_argument("--known", type=Path, default=confirm.half.ROOT / "runs/confirm_content")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"influence": influence, "run": run, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
