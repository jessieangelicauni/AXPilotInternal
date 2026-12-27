"""Does a Korean decision model (Xevn-4B) teach Qwen3.5-0.8B more than the correct answers alone?

Public data written in Korean: KMMLU (HAERAE-HUB/KMMLU) and KoBEST (skt/kobest_v1).
    python scripts/run_korean_student.py teacher
    python scripts/run_korean_student.py run --arm label --seed 0     arms: none, label, smooth, teacher, teacher_avg
    python scripts/run_korean_student.py report [--split dev]
The rule and the split sizes are in configs/korean_student.json.
"""
import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import run_lora_baseline as base

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/korean_student.json").read_text())
base.CONFIG.update(rank=CONFIG["rank"], alpha=CONFIG["alpha"])
TASKS = ("kmmlu", "boolq", "copa", "hellaswag", "wic")


def fetch(repo, pattern):
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, repo_type="dataset", allow_patterns=pattern))


def convert(task, r):
    """One row as (text, instruction, options, answer index)."""
    if task == "kmmlu":
        return r["question"], "정답을 고르세요.", [r[c] for c in "ABCD"], int(r["answer"]) - 1
    if task == "boolq":
        return r["paragraph"], r["question"], ["아니오", "예"], r["label"]
    if task == "copa":
        return r["premise"], f"이 문장의 {r['question']}로 알맞은 것을 고르세요.", [r["alternative_1"], r["alternative_2"]], r["label"]
    if task == "hellaswag":
        return r["context"], "이어질 문장으로 알맞은 것을 고르세요.", [r[f"ending_{k}"] for k in (1, 2, 3, 4)], r["label"]
    return f"{r['context_1']}\n{r['context_2']}", f"두 문장에서 '{r['word']}'의 뜻이 같습니까?", ["아니오", "예"], r["label"]


def encode(tokenizer, text, ask, options):
    """Xevn's own prompt, used for teacher and student alike."""
    body = "\n".join(f"{'ABCDEFG'[k]}. {o}" for k, o in enumerate(options))
    return [t for s in (f"{text}\n\n", f"{ask}\n{body}\nAnswer:") for t in tokenizer.encode(s, add_special_tokens=False)]


def load_split(name, tokenizer):
    kmmlu = fetch("HAERAE-HUB/KMMLU", ["data/*-train.csv", "data/*-test.csv"]) / "data"
    kobest = fetch("skt/kobest_v1", ["*/train.jsonl", "*/validation.jsonl", "*/test.jsonl"])
    items = []
    for task in TASKS:
        part = {"train": "train", "dev": "validation", "test": "test"}[name]
        if task == "kmmlu":
            part = "test" if name == "test" else "train"
            rows = []
            for f in sorted(kmmlu.glob(f"*-{part}.csv")):
                with open(f, encoding="utf-8") as h:
                    rows += [r for r in csv.DictReader(h) if r["answer"] in ("1", "2", "3", "4")]
        else:
            with open(kobest / task / f"{part}.jsonl", encoding="utf-8") as h:
                rows = [json.loads(line) for line in h]
        rows = [convert(task, r) for r in rows]
        random.Random(f"{CONFIG['split_seed']}-{task}-{part}").shuffle(rows)
        # KMMLU train and dev come from the same file, so dev starts after the training rows.
        skip = CONFIG["train"]["kmmlu"] if (task, name) == ("kmmlu", "dev") else 0
        texts, kept = set(), []
        for text, ask, options, answer in rows:
            key = "|".join([text, ask, *options])
            if key in texts or len(encode(tokenizer, text, ask, options)) > CONFIG["max_tokens"]:
                continue
            texts.add(key)
            kept.append({"task": task, "text": text, "ask": ask, "options": options, "answer": answer})
            if len(kept) == skip + CONFIG[name][task]:
                break
        items += [{**x, "id": f"{task}-{name}-{j}"} for j, x in enumerate(kept[skip:])]
    return items


def shifted(n):
    return [*range(1, n), 0]


def logits(model, head, rows, device):
    """Right padding is safe: every layer reads left to right and the last real token is used."""
    length = torch.tensor([len(r) for r in rows], device=device)
    ids = torch.zeros(len(rows), int(length.max()), dtype=torch.long, device=device)
    for j, r in enumerate(rows):
        ids[j, :len(r)] = torch.tensor(r, device=device)
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    return hidden[torch.arange(len(rows), device=device), length - 1].float() @ head.T


@torch.inference_mode()
def score(model, head, tokenizer, items, device, batch):
    """Logits per option, in the original numbering, for the given and the shifted order."""
    rows = []
    for x in items:
        n = len(x["options"])
        for order in (list(range(n)), shifted(n)):
            rows.append((order, encode(tokenizer, x["text"], x["ask"], [x["options"][k] for k in order])))
    values, start = [None] * len(rows), time.time()
    index = sorted(range(len(rows)), key=lambda i: len(rows[i][1]))
    for s in range(0, len(index), batch):
        part = index[s:s + batch]
        for i, v in zip(part, logits(model, head, [rows[i][1] for i in part], device).tolist()):
            values[i] = v
        if s // batch % 50 == 49:
            print(f"{s + batch}/{len(index)} {time.time() - start:.0f}s", flush=True)
    out = []
    for (order, _), v in zip(rows, values):
        back = [0.0] * len(order)
        for position, k in enumerate(order):
            back[k] = v[position]
        out.append(back)
    return [out[i:i + 2] for i in range(0, len(out), 2)]


def target(x, order, arm, teacher):
    n, gold = len(order), torch.zeros(4)
    gold[order.index(x["answer"])] = 1
    if arm == "label":
        return gold
    if arm == "smooth":
        gold *= 0.9
        gold[:n] += 0.1 / n
        return gold
    p = torch.softmax(torch.tensor(teacher[x["id"]]) / CONFIG["teacher_temperature"], -1)
    p = p.mean(0) if arm == "teacher_avg" else p[0 if order[0] == 0 else 1]
    soft = torch.zeros(4)
    soft[:n] = p[order]
    return CONFIG["label_weight"] * gold + (1 - CONFIG["label_weight"]) * soft


def train(model, head, tokenizer, items, arm, seed, teacher, device, params, max_steps):
    rng, batch, rows = random.Random(seed), CONFIG["batch"], []
    for _ in range(CONFIG["epochs"]):
        epoch = []
        for x in rng.sample(items, len(items)):
            # Only the two orders the teacher saw, with the same draw in every arm.
            n = len(x["options"])
            order = rng.choice([list(range(n)), shifted(n)])
            ids = encode(tokenizer, x["text"], x["ask"], [x["options"][k] for k in order])
            epoch.append((ids, target(x, order, arm, teacher), n))
        epoch.sort(key=lambda r: len(r[0]) + rng.random() * 20)
        groups = [epoch[s:s + batch] for s in range(0, len(epoch), batch)]
        rng.shuffle(groups)
        rows += groups
    rows = rows[:max_steps]
    optimizer = torch.optim.AdamW(params, lr=CONFIG["lr"], weight_decay=0.01)
    warm = max(1, len(rows) // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * s / len(rows))))
    model.train()
    losses, start = [], time.time()
    for step, group in enumerate(rows):
        z = logits(model, head, [g[0] for g in group], device)
        unused = torch.arange(4, device=device)[None] >= torch.tensor([g[2] for g in group], device=device)[:, None]
        gold = torch.stack([g[1] for g in group]).to(device)
        # A model with several readouts returns one score table for each. Their losses are averaged.
        tables = z if isinstance(z, tuple) else (z,)
        loss = sum(F.cross_entropy(t.masked_fill(unused, -1e4), gold) for t in tables) / len(tables)
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss is not finite at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step(), schedule.step(), optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if step % 50 == 49:
            print(f"step {step + 1}/{len(rows)} loss {np.mean(losses[-50:]):.3f} {time.time() - start:.0f}s", flush=True)
    model.eval()
    return {"steps": len(rows), "seconds": time.time() - start, "losses": losses}


def load_model(name, device, gpu_gib=None, codes="ABCD"):
    """The letter rows of the tied head are read from the file, so an offloaded head is never needed."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folder = Path(name) if os.path.isdir(name) else Path(
        snapshot_download(name, allow_patterns=["*.json", "*.txt", "*.jinja", "*.safetensors"]))
    tokenizer = AutoTokenizer.from_pretrained(folder)
    where = {"device_map": "auto", "max_memory": {0: f"{gpu_gib}GiB", "cpu": "8GiB"}} if gpu_gib else {}
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16, **where).eval()
    if not gpu_gib:
        model.to(device)
    letters = [tokenizer.encode(" " + c, add_special_tokens=False) for c in codes]
    assert all(len(t) == 1 for t in letters)
    head = None
    for f in sorted(folder.glob("*.safetensors")):
        with safe_open(f, "pt") as h:
            for key in h.keys():
                if key.endswith("embed_tokens.weight"):
                    rows = h.get_slice(key)
                    head = torch.stack([rows[t[0]:t[0] + 1][0] for t in letters]).float().to(device)
    assert head is not None
    return model, tokenizer, head


def report(folder, split, teacher_file):
    runs = {f.stem: json.loads(f.read_text()) for f in sorted(folder.glob("*_s*.json"))}
    runs = {name: d[split] for name, d in runs.items() if split in d}
    if teacher_file.exists() and split == "dev":
        runs["TEACHER"] = json.loads(teacher_file.read_text())["dev"]
    first = next(iter(runs.values()))
    groups = [np.flatnonzero(np.array(first["task"]) == t) for t in TASKS]
    rng = np.random.default_rng(0)
    draws = [[g[rng.integers(0, len(g), (2000, len(g)))] for g in groups]][0]

    def ci(v):
        low, high = np.percentile(np.mean([v[d].mean(1) for d in draws], 0), [2.5, 97.5])
        return f"{np.mean([v[g].mean() for g in groups]):+.3f} ({low:+.3f} to {high:+.3f})"

    right, moved, arms = {}, {}, {}
    for name, d in runs.items():
        assert d["id"] == first["id"]
        pick = np.array([[int(np.argmax(o)) for o in x] for x in d["logits"]])
        right[name] = (pick == np.array(d["answer"])[:, None]).mean(1)
        moved[name] = (pick[:, 0] != pick[:, 1]).astype(float)
        print(f"{name:15s} accuracy {ci(right[name])} changed {ci(moved[name])} | "
              + " ".join(f"{t} {right[name][g].mean():.3f}" for t, g in zip(TASKS, groups)))
        arms.setdefault(name.rsplit("_s", 1)[0], []).append(name)
    gap = lambda d, a, b: ci(np.mean([d[n] for n in arms[a]], 0) - np.mean([d[n] for n in arms[b]], 0))
    for a, b in (("TEACHER", "label"), ("teacher", "label"), ("teacher", "smooth"), ("teacher_avg", "label"),
                 ("teacher_avg", "smooth"), ("teacher_avg", "teacher")):
        if a in arms and b in arms:
            print(f"{a} minus {b}: accuracy {gap(right, a, b)} changed {gap(moved, a, b)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["teacher", "run", "report"])
    p.add_argument("--arm", choices=["none", *CONFIG["arms"]], default="label")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--student", default=CONFIG["student"])
    p.add_argument("--teacher-model", default=CONFIG["teacher"])
    p.add_argument("--gpu-gib", type=float, default=5.5, help="GPU memory for teacher weights; the rest stays in RAM")
    p.add_argument("--device", default="cuda")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--dev-only", action="store_true", help="never opens the test split")
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=ROOT / "runs/korean_student")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    teacher_file, is_teacher = a.out / "teacher.json", a.command == "teacher"
    if a.command == "report":
        return report(a.out, a.split, teacher_file)
    result_file = teacher_file if is_teacher else a.out / f"{a.arm}_s{a.seed}.json"
    if result_file.exists():
        return print(f"{result_file} exists, skipped")
    torch.manual_seed(a.seed)
    offload = a.gpu_gib if is_teacher and a.device == "cuda" else None
    model, tokenizer, head = load_model(a.teacher_model if is_teacher else a.student, a.device, offload)
    names = ("dev", "train") if is_teacher else ("dev",) if a.dev_only else ("dev", "test")
    data = {n: load_split(n, tokenizer) for n in {*names, "train"}}
    if a.limit:
        data = {n: v[::max(1, len(v) // a.limit)] for n, v in data.items()}
    print({k: len(v) for k, v in data.items()}, flush=True)
    result = {}
    if not is_teacher and a.arm != "none":
        teacher = {}
        if a.arm.startswith("teacher"):
            t = json.loads(teacher_file.read_text())["train"]
            teacher = dict(zip(t["id"], t["logits"]))
        params, count = base.add_lora(model)
        print(f"LoRA on {count} layers, {sum(x.numel() for x in params):,} parameters", flush=True)
        result["training"] = train(model, head, tokenizer, data["train"], a.arm, a.seed, teacher, a.device, params, a.max_steps)
    for n in names:
        z = score(model, head, tokenizer, data[n], a.device, 8 if is_teacher else 16)
        result[n] = {**{k: [x[k] for x in data[n]] for k in ("id", "task", "answer")}, "logits": z}
        if n != "test":
            right = [np.mean([int(np.argmax(o)) == x["answer"] for o in v]) for v, x in zip(z, data[n])]
            print(n, {t: round(float(np.mean([r for r, x in zip(right, data[n]) if x["task"] == t])), 3) for t in TASKS}, flush=True)
    if not is_teacher and a.arm != "none":
        torch.save({n: v.detach().cpu() for n, v in model.named_parameters() if v.requires_grad}, result_file.with_suffix(".pt"))
    result_file.write_text(json.dumps(result))
    print(f"wrote {result_file}")


if __name__ == "__main__":
    main()
