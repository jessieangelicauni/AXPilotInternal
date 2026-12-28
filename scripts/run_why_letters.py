"""Where a letter model of Qwen3-1.7B holds the answer, and which layers carry it to the last token.

    python scripts/run_why_letters.py run
    python scripts/run_why_letters.py report
The rule is in configs/why_letters.json. No training of the language model; `run` skips what is finished.
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

import run_confirm_content as confirm

content, student, study = confirm.content, confirm.student, confirm.study
CONFIG = json.loads((confirm.half.ROOT / "configs/why_letters.json").read_text())


def encode(tokenizer, x, order):
    """The prompt of all runs, with the first token of the options and the last token of each option."""
    row = content.encode(tokenizer, x["text"], x["ask"], [x["options"][k] for k in order])
    before = tokenizer.encode(f"{x['text']}\n\n", add_special_tokens=False)
    spans = tokenizer(f"{x['ask']}\nA. ", add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    row.first = len(before) + next(i for i, (_, b) in enumerate(spans) if b > len(x["ask"]) + 1)
    return row


def prepare(tokenizer, items):
    rows = []
    for x in items:
        n = len(x["options"])
        for order in (list(range(n)), student.shifted(n)):
            rows.append((encode(tokenizer, x, order), order.index(x["answer"]), n))
    return rows


class Block:
    """Hides tokens from the tokens after the last option, in some layers only."""

    def __init__(self, model, layers, control=False):
        assert model.config._attn_implementation == "sdpa"
        self.control, self.mask = control, None
        self.handles = [model.model.layers[i].self_attn.register_forward_pre_hook(self.replace, with_kwargs=True) for i in layers]

    def replace(self, _, args, kwargs):
        return args, {**kwargs, "attention_mask": self.mask}

    def set(self, rows, length, device):
        self.mask = torch.ones(length, length, dtype=torch.bool, device=device).tril()[None, None].repeat(len(rows), 1, 1, 1)
        for j, r in enumerate(rows):
            start, stop = r.first, r.ends[-1] + 1
            if self.control:
                start, stop = max(0, start - (stop - start)), start
            self.mask[j, 0, r.ends[-1] + 1:len(r), start:stop] = False

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def forward(model, rows, device, batch, block=None, read=()):
    """Final state of the last token, and the states of the wanted layers at the option ends and the last token."""
    size, layers = model.config.hidden_size, model.model.layers
    last = torch.zeros(len(rows), size)
    states = {n: (torch.zeros(len(rows), 4, size, dtype=torch.float16), torch.zeros(len(rows), size, dtype=torch.float16)) for n in read}
    kept, handles = {}, []
    for n in read:
        def keep(_, args, out, n=n):
            kept[n] = out[0] if isinstance(out, tuple) else out
        handles.append(layers[n - 1].register_forward_hook(keep))
    index = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    for s in range(0, len(index), batch):
        part = index[s:s + batch]
        some = [rows[i][0] for i in part]
        length = max(len(r) for r in some)
        ids, mask = (torch.zeros(len(part), length, dtype=torch.long, device=device) for _ in range(2))
        for j, r in enumerate(some):
            ids[j, :len(r)] = torch.tensor(list(r), device=device)
            mask[j, :len(r)] = 1
        if block:
            block.set(some, length, device)
        final = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        for j, (i, r) in enumerate(zip(part, some)):
            last[i] = final[j, len(r) - 1].float().cpu()
        for n in read:
            h = model.model.norm(kept[n])
            for j, (i, r) in enumerate(zip(part, some)):
                states[n][0][i, :len(r.ends)] = h[j, r.ends].half().cpu()
                states[n][1][i] = h[j, len(r) - 1].half().cpu()
    for h in handles:
        h.remove()
    return last, states


def fit(x, gold, missing, penalty, letters, device):
    w = torch.zeros((x.shape[-1], 4) if letters else x.shape[-1], device=device, requires_grad=True)
    optimizer = torch.optim.LBFGS([w], max_iter=200, history_size=10, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy((x @ w).masked_fill(missing, -1e4), gold) + penalty * w.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return w.detach()


def probe(train, x, rows, seen, letters, device):
    """Accuracy per row of the best of five penalties, chosen on the last fifth of the training questions."""
    places = torch.arange(4, device=device)[None]
    gold = lambda r: torch.tensor([v[1] for v in r], device=device)
    missing = lambda r: places >= torch.tensor([v[2] for v in r], device=device)[:, None]
    cut = int(0.8 * len(rows) / 2) * 2  # Both orders of a question stay on the same side.
    train = train.float().to(device)
    scale = train[:cut].flatten(0, -2).square().mean(0).sqrt() + 1e-6
    train = train / scale
    best = None
    for penalty in CONFIG["probes"]["penalties"]:
        w = fit(train[:cut], gold(rows[:cut]), missing(rows[:cut]), penalty, letters, device)
        z = (train[cut:] @ w).masked_fill(missing(rows[cut:]), -1e4)
        value = (z.argmax(-1) == gold(rows[cut:])).float().mean().item()
        if best is None or value > best[0]:
            best = value, penalty, w
    del train
    z = (x.float().to(device) / scale @ best[2]).masked_fill(missing(seen), -1e4)
    return {"penalty": best[1], "right": (z.argmax(-1) == gold(seen)).int().tolist()}


def run(a):
    reference = AutoTokenizer.from_pretrained(confirm.REFERENCE)
    for name, m in CONFIG["models"].items():
        for seed in CONFIG["seeds"]:
            file = a.out / f"{name}_s{seed}.json"
            if file.exists():
                continue
            torch.manual_seed(seed)
            model, tokenizer, head = confirm.half.load_cut("1.7B", m["layers"], a.models, a.device)
            data, screen = study.load_data(reference)
            data = np.random.default_rng(0).permutation(np.array(data, dtype=object))[::2].tolist()
            if a.limit:
                data, screen = (v[::max(1, len(v) // a.limit)] for v in (data, screen))
            student.base.add_lora(model)
            if not a.untrained:
                weights, parameters = torch.load(a.weights / f"{m['weights']}_s{seed}.pt", weights_only=True), dict(model.named_parameters())
                assert set(weights["lora"]) == {n for n, p in parameters.items() if p.requires_grad}, "other LoRA matrices than in training"
                with torch.no_grad():
                    for n, v in weights["lora"].items():
                        parameters[n].copy_(v)
            model.eval()
            train, test = prepare(tokenizer, data), prepare(tokenizer, screen)
            places, n = torch.arange(4)[None], torch.tensor([r[2] for r in test])
            gold = torch.tensor([r[1] for r in test])

            def letters(last):
                z = (last @ head.float().cpu().T).masked_fill(places >= n[:, None], -1e4)
                return (z.argmax(-1) == gold).int().tolist()

            result = {"task": [x["task"] for x in screen], "probes": {}}
            last, seen = forward(model, test, a.device, a.batch, read=m["read"])
            result["letter"] = letters(last)
            print(f"{file.stem}: {len(data)} questions to fit, {len(screen)} to score", flush=True)
            for layer in m["read"]:  # One layer at a time, to save memory.
                _, states = forward(model, train, a.device, a.batch, read=[layer])
                result["probes"][layer] = {kind: probe(states[layer][k], seen[layer][k], train, test, kind == "last", a.device)
                                           for k, kind in enumerate(("option", "last"))}
                print(f"{file.stem}: layer {layer} done", flush=True)
            if name == "whole":
                for kind, layers in (("none", []), ("lower", range(14)), ("upper", range(14, 28)), ("control", range(14, 28))):
                    block = Block(model, layers, kind == "control")
                    result[f"block_{kind}"] = letters(forward(model, test, a.device, a.batch, block)[0])
                    block.remove()
                assert np.mean(np.array(result["block_none"]) == np.array(result["letter"])) > 0.99
            file.write_text(json.dumps(result))
            print(f"wrote {file}", flush=True)
            del model, head, seen, states
            gc.collect()
            if a.device == "cuda":
                torch.cuda.empty_cache()


def report(a):
    files = {(n, s): a.out / f"{n}_s{s}.json" for n in CONFIG["models"] for s in CONFIG["seeds"]}
    missing = [str(f) for f in files.values() if not f.exists()]
    if missing:
        raise SystemExit("not finished, nothing is opened: " + ", ".join(missing))
    runs = {k: json.loads(f.read_text()) for k, f in files.items()}
    task = np.array(runs["cut", CONFIG["seeds"][0]]["task"])
    groups = [np.flatnonzero(task == t) for t in study.TASKS]
    rng = np.random.default_rng(0)
    draws = [g[rng.integers(0, len(g), (10000, len(g)))] for g in groups]
    level = lambda v: float(np.mean([v[g].mean() for g in groups]))

    def get(name, *path):
        """One row of right answers in percent per seed, averaged over the two option orders."""
        out = []
        for s in CONFIG["seeds"]:
            v = runs[name, s]
            for p in path:
                v = v[p]
            out.append(100 * np.array(v).reshape(-1, 2).mean(1))
        return out

    def show(label, v):
        print(f"{label:28s} {level(np.mean(v, 0)):.1f} | seeds " + " ".join(f"{level(s):.1f}" for s in v)
              + " | " + " ".join(f"{t} {np.mean(v, 0)[g].mean():.1f}" for t, g in zip(study.TASKS, groups)))

    def gap(label, x, y):
        by = [p - q for p, q in zip(x, y)]
        v = np.mean(by, 0)
        low, high = np.percentile(np.mean([v[d].mean(1) for d in draws], 0), [2.5, 97.5])
        print(f"{label}: {level(v):+.1f} ({low:+.1f} to {high:+.1f}), seeds " + " ".join(f"{level(b):+.1f}" for b in by))
        return low, [level(b) for b in by]

    probes = lambda name, layer, kind: get(name, "probes", str(layer), kind, "right")
    for name, m in CONFIG["models"].items():
        show(f"{name} letter", get(name, "letter"))
        for layer in m["read"]:
            for kind in ("option", "last"):
                show(f"{name} layer {layer} {kind}", probes(name, layer, kind))
    for kind in ("lower", "upper", "control"):
        show(f"whole, block {kind}", get("whole", f"block_{kind}"))
    low, by = gap("cut, option probe minus letter", probes("cut", 14, "option"), get("cut", "letter"))
    first = low > 0 and min(by) >= 10
    low, by = gap("cut, option probe minus last-token probe", probes("cut", 14, "option"), probes("cut", 14, "last"))
    second = min(by) >= 10 and max(level(v) for v in probes("cut", 14, "last")) < 50
    _, early = gap("whole, layer 14, option minus last-token probe", probes("whole", 14, "option"), probes("whole", 14, "last"))
    _, late = gap("whole, layer 28, last-token probe minus letter", probes("whole", 28, "last"), get("whole", "letter"))
    third = min(early) >= 10 and min(late) >= -5
    cost = {k: gap(f"whole, cost of block {k}", get("whole", "letter"), get("whole", f"block_{k}"))[1] for k in ("lower", "upper", "control")}
    fourth = all(u >= 20 and l <= u / 4 and c <= 5 for l, u, c in zip(cost["lower"], cost["upper"], cost["control"]))
    for text, passed in (("1 knows", first), ("2 does not arrive", second), ("3 arrives later", third), ("4 upper layers carry it", fourth)):
        print(text, "holds" if passed else "fails")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--untrained", action="store_true", help="for a quick check only, without the trained weights")
    p.add_argument("--out", type=Path, default=confirm.half.ROOT / "runs/why_letters")
    p.add_argument("--weights", type=Path, default=confirm.half.ROOT / "runs/confirm_content")
    p.add_argument("--models", type=Path, default=confirm.half.ROOT / "runs/cut_models")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"run": run, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
