"""More Korean-made cut models, and other readouts on the cut Qwen models.

    python scripts/run_extra_study.py run --part korean
    python scripts/run_extra_study.py report --part korean
Parts are korean, exaone, kanana and rivals. Arms and the rule are in configs/extra_study.json. `run` skips what is finished.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, LlamaConfig

import run_confirm_content as confirm
import run_depth_cut as depth
import run_exaone_check as start

content, student, study = confirm.content, confirm.student, confirm.study
CONFIG = json.loads((confirm.half.ROOT / "configs/extra_study.json").read_text())


class Texts(list):
    """Token numbers of the longest sequence, with one sequence per option and the length of the shared question."""


def encode_text(tokenizer, text, ask, options):
    prompt = [t for s in (f"{text}\n\n", f"{ask}\nAnswer:") for t in tokenizer.encode(s, add_special_tokens=False)]
    every = [[*prompt, *tokenizer.encode(f" {o}", add_special_tokens=False)] for o in options]
    row = Texts(max(every, key=len))
    row.every, row.shared = every, len(prompt)
    return row


def text_logits(model, head, rows, device):
    """Mean log probability of each option's tokens after the question. One sequence per option."""
    flat = [(j, k, s, r.shared) for j, r in enumerate(rows) for k, s in enumerate(r.every)]
    ids = torch.zeros(len(flat), max(len(s) for _, _, s, _ in flat), dtype=torch.long, device=device)
    for i, (_, _, s, _) in enumerate(flat):
        ids[i, :len(s)] = torch.tensor(s, device=device)
    mask = torch.stack([(torch.arange(ids.shape[1], device=device) < len(s)).long() for _, _, s, _ in flat])
    hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    words = model.get_input_embeddings().weight  # All models of this part share it with their output layer.

    def mean(h, true):
        return -F.cross_entropy((h @ words.T).float(), true)

    out = [[torch.full((), -1e4, device=device)] * 4 for _ in rows]
    for i, (j, k, s, shared) in enumerate(flat):
        out[j][k] = checkpoint(mean, hidden[i, shared - 1:len(s) - 1], ids[i, shared:len(s)], use_reentrant=False)
    return torch.stack([torch.stack(o) for o in out])


@torch.no_grad()
def states(model, tokenizer, items, device, batch=16):
    """Option-end states of every question in both option orders, with the right place."""
    rows = []
    for x in items:
        n = len(x["options"])
        for order in (list(range(n)), student.shifted(n)):
            rows.append((student.encode(tokenizer, x["text"], x["ask"], [x["options"][k] for k in order]), order.index(x["answer"]), n))
    out = torch.zeros(len(rows), 4, model.config.get_text_config().hidden_size)
    index = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    for s in range(0, len(index), batch):
        part = index[s:s + batch]
        # An identity head returns the states themselves; missing options stay zero.
        ends = [rows[i][0].ends for i in part]
        length = max(len(rows[i][0]) for i in part)
        ids, mask = (torch.zeros(len(part), length, dtype=torch.long, device=device) for _ in range(2))
        for j, i in enumerate(part):
            ids[j, :len(rows[i][0])] = torch.tensor(list(rows[i][0]), device=device)
            mask[j, :len(rows[i][0])] = 1
        hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state.float().cpu()
        for j, i in enumerate(part):
            out[i, :len(ends[j])] = hidden[j, ends[j]]
    return out, torch.tensor([r[1] for r in rows]), torch.tensor([r[2] for r in rows])


def fit(x, gold, n, penalty, device):
    x, gold = x.to(device), gold.to(device)
    missing = torch.arange(4, device=device)[None] >= n.to(device)[:, None]
    w = torch.zeros(x.shape[-1], device=device, requires_grad=True)
    optimizer = torch.optim.LBFGS([w], max_iter=300, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy((x @ w).masked_fill(missing, -1e4), gold) + penalty * w.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return w.detach().cpu()


def frozen(model, tokenizer, data, screen, test, device):
    begin = time.time()
    x, gold, n = states(model, tokenizer, data, device)
    scale = x.flatten(0, 1).square().mean(0).sqrt() + 1e-6  # One size per number, so a single penalty fits all.
    dev, right, m = states(model, tokenizer, screen, device)
    task = np.repeat([q["task"] for q in screen], 2)
    best = None
    for penalty in CONFIG["frozen_penalties"]:
        w = fit(x / scale, gold, n, penalty, device)
        z = (dev / scale @ w).masked_fill(torch.arange(4)[None] >= m[:, None], -1e4)
        hit = (z.argmax(-1) == right).numpy()
        value = 100 * np.mean([hit[task == t].mean() for t in study.TASKS if (task == t).any()])
        print(f"penalty {penalty}: {value:.1f} on the exploratory questions", flush=True)
        if best is None or value > best[0]:
            best = value, penalty, w
    x, _, n = states(model, tokenizer, test, device)
    z = (x / scale @ best[2]).masked_fill(torch.arange(4)[None] >= n[:, None], -1e4).tolist()
    out = []
    for i, q in enumerate(test):
        size = len(q["options"])
        shift = [0.0] * size
        for place, k in enumerate(student.shifted(size)):
            shift[k] = z[2 * i + 1][place]
        out.append([z[2 * i][:size], shift])
    return out, {"penalty": best[1], "exploratory": best[0], "seconds": time.time() - begin, "losses": []}


def load(m, a):
    if m.get("first_layers_only"):  # The upper half is never used, so it is never downloaded.
        folder = a.models / f"{m['name'].split('/')[1]}_{m['layers']}"
        depth.fetch_cut(m["name"], m["layers"], folder, ("tokenizer.json", "tokenizer_config.json"), single=True)
        m = {**m, "name": str(folder)}
        # Kanana sets its head size (128) itself, which the layers use. The check of the library assumes it is not set.
        LlamaConfig.__class_validators__ = [v for v in LlamaConfig.__class_validators__ if v.__name__ != "validate_architecture"]
    return confirm.load(m, a, a.device)


def run(a):
    reference = AutoTokenizer.from_pretrained(confirm.REFERENCE)
    for seed in CONFIG["seeds"]:
        for name, m in CONFIG["models"].items():
            if m["part"] != a.part or a.only not in (None, name):
                continue
            for readout in m["readouts"]:
                file = a.out / f"{name}_{readout}_s{seed}.json"
                if file.exists() or (readout == "frozen" and seed != CONFIG["seeds"][0]):
                    continue
                torch.manual_seed(seed)
                student.encode, student.logits = confirm.PLAIN  # The data filter must be the same for every arm.
                model, tokenizer, head = load(m, a)
                data, screen = study.load_data(reference)
                test = confirm.test_items(reference)
                text = lambda x: "|".join([x["text"], x["ask"], *x["options"]])
                seen = {text(x) for x in test}
                data = [x for x in data if text(x) not in seen]
                if a.limit:
                    data, screen, test = (v[::max(1, len(v) // a.limit)] for v in (data, screen, test))
                if m["family"] == "qwen3.5" and readout != "text":
                    study.prepare(model, "attention")  # Not for text: a token must not see the words it predicts.
                    student.logits = confirm.PLAIN[1] if readout == "letter" else content.logits
                if readout == "frozen":
                    student.encode = content.encode
                    model.gradient_checkpointing_disable()
                    model.eval()
                    z, training = frozen(model, tokenizer, data, screen, test, a.device)
                else:
                    params, count = student.base.add_lora(model)
                    model.gradient_checkpointing_enable({"use_reentrant": False})
                    if readout == "content":
                        student.encode, student.logits = content.encode, content.logits
                        head = torch.nn.Parameter(torch.zeros(model.config.get_text_config().hidden_size, device=a.device))
                        params = [*params, head]
                    if readout == "text":
                        assert model.config.get_text_config().tie_word_embeddings or getattr(model.config, "tie_word_embeddings", False)
                        student.encode, student.logits = encode_text, text_logits
                    if m["start_token"]:
                        student.encode = start.with_start(student.encode, tokenizer.bos_token_id)
                    print(f"{file.stem}: {len(data)} training, {len(test)} test questions, LoRA on {count} matrices", flush=True)
                    training = student.train(model, head, tokenizer, data, "label", seed, {}, a.device, params, a.max_steps)
                    torch.cuda.empty_cache()
                    z = student.score(model, head, tokenizer, test, a.device, 8 if readout == "text" else 16)
                file.write_text(json.dumps({**{k: [x[k] for x in test] for k in ("id", "task", "answer")},
                                            "logits": z, "training": training}))
                print(f"wrote {file}", flush=True)
                del model, head
                params = None
                gc.collect()
                torch.cuda.empty_cache()


@torch.inference_mode()
def latency(a):
    """One question with 60 tokens and four options of 10 tokens, content and text in turns on the same cut model."""
    file, results = a.out / "latency.json", {}
    for name, m in CONFIG["models"].items():
        if m["part"] != "rivals":
            continue
        model, _, _ = confirm.load(m, a, a.device)
        if m["family"] == "qwen3.5" and a.device == "cuda":
            confirm.timing.use_fast_kernels(model)
        model.eval()
        numbers = torch.randint(1000, 20000, (100,)).tolist()
        one = content.Row(numbers)
        one.ends = [69, 79, 89, 99]
        four = Texts(numbers[:70])
        four.every, four.shared = [numbers[:60] + numbers[60 + 10 * k:70 + 10 * k] for k in range(4)], 60
        vector = torch.zeros(model.config.get_text_config().hidden_size, device=a.device)
        times = {"content": [], "text": []}
        for k in range(a.runs + 10):
            for readout, f, row in (("content", content.logits, one), ("text", text_logits, four)):
                if a.device == "cuda":
                    torch.cuda.synchronize()
                begin = time.perf_counter()
                f(model, vector, [row], a.device).cpu()
                if k >= 10:
                    times[readout].append(1000 * (time.perf_counter() - begin))
        results[name] = {r: round(float(np.median(t)), 2) for r, t in times.items()}
        print(name, results[name], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    file.write_text(json.dumps(results, indent=1))


def report(a):
    known = confirm.half.ROOT / "runs/confirm_content"
    files, pairs = {}, []
    for name, m in CONFIG["models"].items():
        if m["part"] != a.part or a.only not in (None, name):
            continue
        for r in m["readouts"]:
            files[f"{name}_{r}"] = [a.out / f"{name}_{r}_s{s}.json" for s in (CONFIG["seeds"][:1] if r == "frozen" else CONFIG["seeds"])]
        if a.part == "rivals":
            files |= {f"{name}_{r}": [known / f"{name}_{r}_s{s}.json" for s in CONFIG["seeds"]] for r in ("letter", "content")}
            pairs += [(f"{name}_content", f"{name}_frozen"), (f"{name}_content", f"{name}_text"), (f"{name}_text", f"{name}_letter")]
        else:
            pairs.append((f"{name}_content", f"{name}_letter"))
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
    for n, v in right.items():
        print(f"{n:28s} {level(np.mean(v, 0)):.1f} | seeds " + " ".join(f"{level(s):.1f}" for s in v)
              + " | " + " ".join(f"{t} {np.mean(v, 0)[g].mean():.1f}" for t, g in zip(study.TASKS, groups)))
    for x, y in pairs:
        v = np.mean(right[x], 0) - np.mean(right[y], 0)
        low, high = np.percentile(np.mean([v[d].mean(1) for d in draws], 0), [2.5, 97.5])
        # A frozen head has one run, which is compared with every seed of the other arm.
        by = [level(p - q) for p, q in zip(right[x], right[y] * (len(right[x]) if len(right[y]) == 1 else 1))]
        text = f"{x} minus {y}: {level(v):+.1f} ({low:+.1f} to {high:+.1f}), seeds " + " ".join(f"{b:+.1f}" for b in by)
        if y.endswith("_text"):
            text += ", content is competitive" if level(v) >= -1 and low > -2 else ", text is better"
        elif x.endswith("_content"):
            passed = level(v) >= 3 and low > 0 and (y.endswith("_frozen") or min(by) > 0)
            text += ", holds" if passed else ", fails"
        print(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "latency", "report"])
    p.add_argument("--part", choices=["korean", "exaone", "kanana", "rivals"], default="korean")
    p.add_argument("--only", choices=list(CONFIG["models"]), help="run or report one model of the part")
    p.add_argument("--device", default="cuda")
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=confirm.half.ROOT / "runs/extra_study")
    p.add_argument("--models", type=Path, default=confirm.half.ROOT / "runs/cut_models")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"run": run, "latency": latency, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
