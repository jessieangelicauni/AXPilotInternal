"""Does "most weights, at least half of the layers" pick the best model for a latency budget in another family?

    python scripts/run_half_depth.py latency     (no training, only configs are downloaded)
    python scripts/run_half_depth.py train       (only if gate 1 passes)
    python scripts/run_half_depth.py report
Models and the rule are in configs/half_depth.json. `train` skips what is finished.
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModel

import run_depth_cut as depth
import run_korean_student as student
import run_two_way as study
from measure_depth_latency import measure

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/half_depth.json").read_text())
MODELS = CONFIG["models"]
PAIRS = [(size, n) for size, m in MODELS.items() for n in m["cuts"]]


def shape(size, layers):
    config = AutoConfig.from_pretrained(Path(hf_hub_download(MODELS[size]["name"], "config.json")).parent)
    config.num_hidden_layers, config.layer_types = layers, config.layer_types[:layers]
    return config


def weights(size, layers):
    c = shape(size, layers)
    heads, group, dim, width = c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.hidden_size
    return layers * (2 * width * dim * (heads + group) + 3 * width * c.intermediate_size)


def latency(a):
    results = {}
    for size, layers in (*PAIRS, PAIRS[0]):  # The first one again at the end, to show drift.
        config = shape(size, layers)
        config.vocab_size, config.pad_token_id = 1000, None
        with torch.device(a.device):
            torch.set_default_dtype(torch.bfloat16)
            model = AutoModel.from_config(config).eval()
            torch.set_default_dtype(torch.float32)
        name = f"{size}/{layers}"
        rows = [measure(model, b, n, a.device, a.runs) for b, n in ((1, 100), (1, 300), (16, 100))]
        results[name + (" again" if name in results else "")] = rows
        print(name, json.dumps(rows), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    (a.out / "latency.json").write_text(json.dumps(results, indent=1))
    gate(results)


def fitting(times):
    """Pairs of gate 1: a larger model at half depth against a full smaller one."""
    pairs = (("1.7B/14", "0.6B/28"), ("4B/18", "0.6B/28"), ("4B/18", "1.7B/28"))
    ratio = {p: times[p[0]][0]["median_ms"] / times[p[1]][0]["median_ms"] for p in pairs}
    return ratio, [p for p in pairs if ratio[p] <= 1.1]


def gate(times):
    ratio, fits = fitting(times)
    for (a, b), r in ratio.items():
        print(f"{a} takes {r:.2f} times {b}")
    print("gate 1:", "PASSED" if fits else "FAILED")


def load_cut(size, layers, models, device):
    m = MODELS[size]
    # The full 4B is never needed, so only its first layers are downloaded.
    source = m["name"] if max(m["cuts"]) == m["layers"] else str(depth.fetch_cut(m["name"], max(m["cuts"]), models / f"qwen3_{size}"))
    model, tokenizer, head = student.load_model(source, "cpu")
    model.model.layers = model.model.layers[:layers]
    model.config.num_hidden_layers, model.config.layer_types = layers, model.config.layer_types[:layers]
    gc.collect()
    return model.to(device), tokenizer, head.to(device)


def train(a):
    for size, layers in PAIRS:
        file = a.out / f"{size}_{layers}_s{a.seed}.json"
        if file.exists():
            continue
        torch.manual_seed(a.seed)
        model, tokenizer, head = load_cut(size, layers, a.models, a.device)
        data, screen = study.load_data(tokenizer)
        if a.limit:
            data, screen = (v[::max(1, len(v) // a.limit)] for v in (data, screen))
        params, count = student.base.add_lora(model)
        # Saves memory by recomputing activations, as study.prepare does for the first family. Same result.
        model.gradient_checkpointing_enable({"use_reentrant": False})
        print(f"{size}/{layers}: {len(data)} training, {len(screen)} screen questions, LoRA on {count} matrices", flush=True)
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
    times = json.loads((a.out / "latency.json").read_text())
    gate(times)
    names, right, score, first = [f"{s}/{n}" for s, n in PAIRS], {}, {}, None
    for name in names:
        d = json.loads((a.out / f"{name.replace('/', '_')}_s{a.seed}.json").read_text())
        first = first or d
        assert d["id"] == first["id"]
        right[name] = np.array([np.mean([int(np.argmax(o)) == y for o in v]) for v, y in zip(d["logits"], d["answer"])])
        groups = [np.flatnonzero(np.array(d["task"]) == t) for t in study.TASKS]
        by = [100 * right[name][g].mean() for g in groups]
        score[name] = np.mean(by)
        print(f"{name:8s} {times[name][0]['median_ms']:5.1f} ms | {score[name]:.1f} | "
              + " ".join(f"{t} {v:.1f}" for t, v in zip(study.TASKS, by))
              + f" | last loss {np.mean(d['training']['losses'][-100:]):.3f} | {d['training']['seconds']:.0f} s")
    rng = np.random.default_rng(0)
    passed = []
    for big, small in fitting(times)[1]:
        gap = 100 * (right[big] - right[small])
        draws = np.mean([gap[g[rng.integers(0, len(g), (10000, len(g)))]].mean(1) for g in groups], 0)
        low, high = np.percentile(draws, [2.5, 97.5])
        mean = np.mean([gap[g].mean() for g in groups])
        passed.append(mean >= 3 and low > 0)
        print(f"test 1, {big} minus {small}: {mean:+.1f} ({low:+.1f} to {high:+.1f})")
    print("test 1:", "PASSED" if passed and all(passed) else "FAILED")
    cost = {n: times[n][0]["median_ms"] for n in names}
    size = {f"{s}/{n}": weights(s, n) for s, n in PAIRS}
    full = {f"{s}/{n}": n / MODELS[s]["layers"] for s, n in PAIRS}
    rules = {"at least half": lambda n: full[n] >= 0.5, "any depth": lambda n: True, "full only": lambda n: full[n] == 1}
    start = min(cost[n] for n in names if full[n] >= 0.5)
    lost = {r: [] for r in rules}
    for budget in np.arange(start, max(cost.values()) + 0.1, 0.1):
        fits = [n for n in names if cost[n] <= budget + 1e-9]
        best = max(score[n] for n in fits)
        for r, allowed in rules.items():
            picks = [n for n in fits if allowed(n)]
            lost[r].append(best - score[max(picks, key=size.get)] if picks else np.nan)
    ours = np.array(lost.pop("at least half"))
    print(f"test 2, at least half: mean loss {ours.mean():.2f}, worst {ours.max():.1f}, {len(ours)} budgets")
    ok = ours.mean() <= 1 and ours.max() <= 3
    for r, v in lost.items():  # Compared only at the budgets where the rival has something to pick.
        v, known = np.array(v), ~np.isnan(v)
        print(f"test 2, {r}: mean loss {v[known].mean():.2f}, worst {v[known].max():.1f}, {known.sum()} budgets, "
              f"where ours loses {ours[known].mean():.2f}")
        ok = ok and ours[known].mean() < v[known].mean()
    print("test 2:", "PASSED" if ok else "FAILED")
    for low, half in (("1.7B/10", "1.7B/14"), ("4B/12", "4B/18")):
        print(f"test 3, {low} minus {half}: {score[low] - score[half]:+.1f} (limit at half depth if -10 or lower)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["latency", "train", "report"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=ROOT / "runs/half_depth")
    p.add_argument("--models", type=Path, default=ROOT / "runs/cut_models")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"latency": latency, "train": train, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
