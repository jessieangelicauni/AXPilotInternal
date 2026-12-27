"""Fresh seeds, closed test data and a third family for the content readout on cut models.

    python scripts/run_confirm_content.py latency
    python scripts/run_confirm_content.py run
    python scripts/run_confirm_content.py report
Models and the rule are in configs/confirm_content.json. `run` skips what is finished.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

import measure_depth_latency as timing
import run_content_readout as content
import run_half_depth as half
import run_korean_student as student
import run_size_and_cut as cuts
import run_two_way as study

CONFIG = json.loads((half.ROOT / "configs/confirm_content.json").read_text())
PLAIN = student.encode, student.logits
REFERENCE = "Qwen/Qwen3-0.6B"  # Its tokenizer decides which long questions are left out, so all models get the same ones.


def load(m, a, device):
    if m["family"] == "qwen3.5":
        return cuts.load_cut(m["size"], m["layers"], device)
    if m["family"] == "qwen3":
        return half.load_cut(m["size"], m["layers"], a.models, device)
    model, tokenizer, head = student.load_model(m["name"], "cpu")
    model.model.layers = model.model.layers[:m["layers"]]
    model.config.num_hidden_layers = m["layers"]
    if getattr(model.config, "layer_types", None):
        model.config.layer_types = model.config.layer_types[:m["layers"]]
    gc.collect()
    return model.to(device), tokenizer, head.to(device)


def test_items(tokenizer):
    """Closed test questions, in the same form as the training ones."""
    size, before = CONFIG["test"], student.CONFIG
    student.CONFIG = {**before, "test": {**size, "kmmlu": size["kmmlu_skip"] + size["kmmlu"]}}
    rows = student.load_split("test", tokenizer)
    student.CONFIG = before
    return [x for x in rows if x["task"] != "kmmlu" or int(x["id"].rsplit("-", 1)[1]) >= size["kmmlu_skip"]]


def run(a):
    reference = AutoTokenizer.from_pretrained(REFERENCE)
    for seed in CONFIG["seeds"]:
        for name, m in CONFIG["models"].items():
            if m["family"] not in a.families:
                continue
            for readout in m["readouts"]:
                file = a.out / f"{name}_{readout}_s{seed}.json"
                if file.exists():
                    continue
                torch.manual_seed(seed)
                student.encode, student.logits = PLAIN  # The data filter must be the same for both readouts.
                model, tokenizer, head = load(m, a, a.device)
                data, _ = study.load_data(reference)
                test = test_items(reference)
                text = lambda x: "|".join([x["text"], x["ask"], *x["options"]])
                seen = {text(x) for x in test}
                data = [x for x in data if text(x) not in seen]
                if a.limit:
                    data, test = (v[::max(1, len(v) // a.limit)] for v in (data, test))
                params, count = student.base.add_lora(model)
                if m["family"] == "qwen3.5":
                    study.prepare(model, "attention")
                else:
                    model.gradient_checkpointing_enable({"use_reentrant": False})
                if readout == "content":
                    student.encode, student.logits = content.encode, content.logits
                    head = torch.nn.Parameter(torch.zeros(model.config.get_text_config().hidden_size, device=a.device))
                    params = [*params, head]
                print(f"{file.stem}: {len(data)} training, {len(test)} test questions, LoRA on {count} matrices", flush=True)
                training = student.train(model, head, tokenizer, data, "label", seed, {}, a.device, params, a.max_steps)
                torch.cuda.empty_cache()
                # Kept so that later tests, such as the application, need no new training. Does not touch the scores.
                torch.save({"head": head.detach().to("cpu", torch.float16) if readout == "content" else None,
                            "lora": {n: v.detach().to("cpu", torch.float16) for n, v in model.named_parameters() if v.requires_grad}},
                           file.with_suffix(".pt"))
                z = student.score(model, head, tokenizer, test, a.device, 16)
                file.write_text(json.dumps({**{k: [x[k] for x in test] for k in ("id", "task", "answer")},
                                            "logits": z, "training": training}))
                print(f"wrote {file}", flush=True)
                del model, head, params
                gc.collect()
                torch.cuda.empty_cache()


@torch.inference_mode()
def latency(a):
    """Time from token numbers to the option scores. Both readouts are timed on the same loaded model, in turns."""
    file = a.out / "latency.json"
    results = json.loads(file.read_text()) if file.exists() else {}
    names = [n for n, m in CONFIG["models"].items() if m["family"] in a.families]
    for turn, name in enumerate((*names, names[0])):  # The first one again at the end, to show drift.
        m = CONFIG["models"][name]
        model, _, head = load(m, a, a.device)
        if m["family"] == "qwen3.5":
            study.prepare(model, "attention")
            letter = student.logits
            if a.device == "cuda":
                timing.use_fast_kernels(model)
        else:
            letter = PLAIN[1]
        model.eval()
        vector, rows = torch.zeros(model.config.get_text_config().hidden_size, device=a.device), []
        for batch, tokens in ((1, 100), (1, 300), (16, 100)):
            prompts = []
            for _ in range(batch):
                row = content.Row(torch.randint(1000, 20000, (tokens,)).tolist())
                row.ends = [tokens - 40, tokens - 30, tokens - 20, tokens - 10]
                prompts.append(row)
            times = {"letter": [], "content": []}
            for k in range(a.runs + 10):
                for readout, f, h in (("letter", letter, head), ("content", content.logits, vector)):
                    if a.device == "cuda":
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    f(model, h, prompts, a.device).cpu()
                    if k >= 10:
                        times[readout].append(1000 * (time.perf_counter() - start))
            rows.append({"batch": batch, "tokens": tokens, **{r: {"median_ms": round(float(np.median(t)), 2),
                         "p95_ms": round(float(np.percentile(t, 95)), 2)} for r, t in times.items()}})
        peak = round(torch.cuda.max_memory_allocated() / 2**20) if a.device == "cuda" else None
        results[name + (" again" if turn == len(names) else "")] = {"peak_mib": peak, "runs": rows}
        print(name, json.dumps(rows), flush=True)
        del model, head
        gc.collect()
        if a.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    file.write_text(json.dumps(results, indent=1))


def report(a):
    names = [f"{n}_{r}" for n, m in CONFIG["models"].items() for r in m["readouts"]]
    files = {(n, s): a.out / f"{n}_s{s}.json" for n in names for s in CONFIG["seeds"]}
    missing = [str(f) for f in files.values() if not f.exists()]
    if missing:
        raise SystemExit("not finished, nothing is opened: " + ", ".join(missing))
    times = json.loads((a.out / "latency.json").read_text())
    ms = lambda n: times[n.rsplit("_", 1)[0]]["runs"][0][n.rsplit("_", 1)[1]]["median_ms"]
    right, order = {}, None
    for key, file in files.items():
        d = json.loads(file.read_text())
        right[key] = {i: (t, np.mean([int(np.argmax(o)) == y for o in v]))
                      for i, t, v, y in zip(d["id"], d["task"], d["logits"], d["answer"])}
        assert order is None or list(right[key]) == order, "the test questions differ between models"
        order = list(right[key])
    task = np.array([right[names[0], CONFIG["seeds"][0]][i][0] for i in order])
    right = {k: 100 * np.array([v[i][1] for i in order]) for k, v in right.items()}
    groups = [np.flatnonzero(task == t) for t in study.TASKS]
    rng = np.random.default_rng(0)
    draws = [g[rng.integers(0, len(g), (10000, len(g)))] for g in groups]
    level = lambda v: float(np.mean([v[g].mean() for g in groups]))
    for n in names:
        seeds = [right[n, s] for s in CONFIG["seeds"]]
        print(f"{n:28s} {ms(n):5.1f} ms | {level(np.mean(seeds, 0)):.1f} | seeds " + " ".join(f"{level(v):.1f}" for v in seeds)
              + " | " + " ".join(f"{t} {np.mean(seeds, 0)[g].mean():.1f}" for t, g in zip(study.TASKS, groups)))

    def gap(x, y):
        by = [right[x, s] - right[y, s] for s in CONFIG["seeds"]]
        v = np.mean(by, 0)
        low, high = np.percentile(np.mean([v[d].mean(1) for d in draws], 0), [2.5, 97.5])
        print(f"{x} minus {y}: {level(v):+.1f} ({low:+.1f} to {high:+.1f}), seeds " + " ".join(f"{level(b):+.1f}" for b in by))
        return level(v), low, min(level(b) for b in by)

    for n in CONFIG["repair"]:
        mean, low, worst = gap(f"{n}_content", f"{n}_letter")
        print("  claim 1", "holds" if mean >= 3 and low > 0 and worst > 0 else "fails")
    for big, small in CONFIG["speed"]:
        mean, low, _ = gap(f"{big}_content", f"{small}_letter")
        ratio = ms(f"{big}_content") / ms(f"{small}_letter")
        print(f"  claim 2 {'holds' if ratio <= 0.65 and mean >= -1 and low > -2 else 'fails'}, time ratio {ratio:.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["latency", "run", "report"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--families", nargs="+", default=["qwen3.5", "qwen3", "korean"], help="run or time only these")
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=half.ROOT / "runs/confirm_content")
    p.add_argument("--models", type=Path, default=half.ROOT / "runs/cut_models")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"latency": latency, "run": run, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
