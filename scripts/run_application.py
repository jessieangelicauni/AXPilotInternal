"""Short Korean messages with categories that were never trained (configs/application.json).

    python scripts/run_application.py ours       the trained models of run_confirm_content.py, no new training
    python scripts/run_application.py rivals     models that also need no labels
    python scripts/run_application.py encoder    klue/roberta-base with a few labels per category
    python scripts/run_application.py report
Every command skips what is finished. The rule is in the config.
"""
import argparse
import gc
import gzip
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

import measure_depth_latency as timing
import run_confirm_content as confirm
import run_content_readout as content
import run_korean_student as student
import run_two_way as study

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/application.json").read_text(encoding="utf-8"))
PILOT = json.loads((ROOT / "configs/application_pilot.json").read_text(encoding="utf-8"))["tasks"]
CODES = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ASK = {"routing": "이 말은 어느 분야의 요청인가?", "topic": "이 뉴스 제목의 주제는 무엇인가?"}
NOUL = {"routing": "이 말은 '{}' 분야의 요청인가?", "topic": "이 뉴스 제목의 주제는 '{}'인가?"}
NAMES = {task: list(PILOT[task]["labels"].values()) for task in ASK}
WARM_UP, TIMED = 10, 100


def texts(task, split):
    """All public rows of one split as (text, category number), in the order of the pilot."""
    if task == "routing":
        file = hf_hub_download("mteb/amazon_massive_intent", f"{split}/ko.json.gz", repo_type="dataset")
        with gzip.open(file, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        keys = list(PILOT[task]["labels"])
        rows = [(r["text"], keys.index(r["label"].split("_")[0])) for r in rows]
    else:
        part = "validation" if split == "test" else "train"
        file = hf_hub_download("klue/klue", f"ynat/{part}-00000-of-00001.parquet", repo_type="dataset")
        rows = [(r.title, int(r.label)) for r in pd.read_parquet(file).itertuples()]
    random.Random(f"application-{task}").shuffle(rows)
    return rows


def load_items(limit=None):
    """Choice, noul and score questions. The 600 messages of the pilot are left out."""
    items = []
    for task in ASK:
        rows = texts(task, "test")[PILOT[task]["items"]:][:2000 if task == "topic" else None]
        rng = random.Random(f"noul-{task}")
        for i, (text, label) in enumerate(rows[:limit]):
            items.append({"id": f"{task}-{i}", "task": task, "text": text, "ask": ASK[task], "options": NAMES[task], "answer": label})
            other = rng.choice([k for k in range(len(NAMES[task])) if k != label])
            true = rng.random() < 0.5
            items.append({"id": f"noul-{task}-{i}", "task": f"noul-{task}", "text": text,
                          "ask": NOUL[task].format(NAMES[task][label if true else other]),
                          "options": ["아니다", "그렇다"], "answer": int(true)})
    file = hf_hub_download("klue/klue", "sts/validation-00000-of-00001.parquet", repo_type="dataset")
    for i, r in enumerate(list(pd.read_parquet(file).itertuples())[:limit]):
        items.append({"id": f"score-{i}", "task": "score", "text": f"문장 1: {r.sentence1}\n문장 2: {r.sentence2}",
                      "ask": "두 문장의 의미는 얼마나 비슷한가?", "options": [f"{k}점" for k in range(6)], "answer": float(r.labels["real-label"])})
    return items


def encode(tokenizer, text, ask, options):
    """The training prompt for any number of options up to 26, with the position of each option's last token."""
    row = content.Row(tokenizer.encode(f"{text}\n\n", add_special_tokens=False))
    before, prompt, last = len(row), f"{ask}\n", []
    for code, option in zip(CODES, options, strict=False):
        prompt += f"{code}. {option}"
        last.append(len(prompt) - 1)
        prompt += "\n"
    part = tokenizer(prompt + "Answer:", add_special_tokens=False, return_offsets_mapping=True)
    row += part["input_ids"]
    row.ends = [before + max(i for i, (a, b) in enumerate(part["offset_mapping"]) if a <= c < b) for c in last]
    return row


def content_logits(model, head, rows, device):
    """content.logits for any number of options."""
    width, length = max(len(r.ends) for r in rows), torch.tensor([len(r) for r in rows], device=device)
    ids = torch.zeros(len(rows), int(length.max()), dtype=torch.long, device=device)
    ends = torch.zeros(len(rows), width, dtype=torch.long, device=device)
    missing = torch.ones(len(rows), width, dtype=torch.bool, device=device)
    for j, r in enumerate(rows):
        ids[j, :len(r)] = torch.tensor(list(r), device=device)
        ends[j, :len(r.ends)] = torch.tensor(r.ends, device=device)
        missing[j, :len(r.ends)] = False
    mask = (torch.arange(ids.shape[1], device=device)[None] < length[:, None]).long()
    hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    states = hidden[torch.arange(len(rows), device=device)[:, None], ends].float()
    return (states @ head).masked_fill(missing, -1e4)


def milliseconds(f, device):
    times = []
    for k in range(WARM_UP + TIMED):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        f(k)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
    return round(float(np.median(times[WARM_UP:])), 2)


def peak(device):
    return round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None


def clear():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


@torch.inference_mode()
def ours(a):
    items = load_items(a.limit)
    names = [(n, r) for n in CONFIG["ours"] for r in CONFIG["readouts"]] + [(n, "letter") for n in CONFIG["full_small_models_by_letter"]]
    for seed in a.seeds:
        for name, readout in names:
            file, saved = a.out / f"{name}_{readout}_s{seed}.json", a.weights / f"{name}_{readout}_s{seed}.pt"
            if file.exists() or name not in a.only:
                continue
            m = confirm.CONFIG["models"][name]
            model, tokenizer, _ = confirm.load(m, a, a.device)
            with torch.inference_mode(False):
                student.base.add_lora(model)
            weights, parameters = torch.load(saved, weights_only=True), dict(model.named_parameters())
            assert set(weights["lora"]) == {n for n, p in parameters.items() if p.requires_grad}, "other LoRA matrices than in training"
            for n, v in weights["lora"].items():
                parameters[n].copy_(v)
            letter_logits = confirm.PLAIN[1]
            if m["family"] == "qwen3.5":
                study.prepare(model, "attention")
                letter_logits = student.logits
            if readout == "content":
                head, readout_logits = weights["head"].float().to(a.device), content_logits
            else:
                codes = [tokenizer.encode(" " + c, add_special_tokens=False) for c in CODES]
                assert all(len(c) == 1 for c in codes)
                head, readout_logits = model.get_input_embeddings().weight[[c[0] for c in codes]].float(), letter_logits
            model.eval()
            student.encode, student.logits = encode, readout_logits
            z = student.score(model, head, tokenizer, items, a.device, 16)
            memory = peak(a.device)
            if m["family"] == "qwen3.5" and a.device == "cuda":
                timing.use_fast_kernels(model)
            times = {}
            for task in ASK:
                rows = [encode(tokenizer, x["text"], x["ask"], x["options"]) for x in items if x["task"] == task][:WARM_UP + TIMED]
                times[task] = milliseconds(lambda k: readout_logits(model, head, [rows[k % len(rows)]], a.device).cpu(), a.device)
            # Letters beyond the options are dropped here, as in training.
            z = [[o[:len(x["options"])] for o in v] for v, x in zip(z, items)]
            write(file, items, z, times, memory)
            del model, head, parameters
            clear()


def write(file, items, z, times, memory):
    file.write_text(json.dumps({**{k: [x[k] for x in items] for k in ("id", "task", "answer")},
                                "logits": z, "ms": times, "peak_mib": memory}))
    print(f"wrote {file} {times}", flush=True)


def rival(name, device):
    """Returns f(text, labels, task) with one score per label for one message, everything included except the label vectors."""
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

    dtype = torch.float16 if device == "cuda" else torch.float32
    if "Reranker" in name:
        tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
        yes, no = tokenizer.convert_tokens_to_ids("yes"), tokenizer.convert_tokens_to_ids("no")
        start = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. "
                 "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
        end = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

        def f(text, labels, task):
            prompts = [f"{start}<Instruct>: Given a Korean text, find the category it belongs to\n<Query>: {text}\n<Document>: {x}{end}" for x in labels]
            batch = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
            z = model(**batch, logits_to_keep=1).logits[:, -1].float()
            return (z[:, yes] - z[:, no]).tolist()
        return f
    tokenizer = AutoTokenizer.from_pretrained(name)
    if "nli" in name:
        model = AutoModelForSequenceClassification.from_pretrained(name, dtype=torch.float32).to(device).eval()
        entail = next(i for i, x in model.config.id2label.items() if x.lower().startswith("entail"))

        def f(text, labels, task):
            batch = tokenizer([text] * len(labels), [f"이 글의 주제는 {x}이다." for x in labels], padding=True, return_tensors="pt").to(device)
            return model(**batch).logits.float().log_softmax(-1)[:, entail].tolist()
        return f
    model, known = AutoModel.from_pretrained(name, dtype=dtype).to(device).eval(), {}
    last = "Qwen3" in name

    def embed(texts):
        out = []
        for t in texts:
            hidden = model(**tokenizer(t, return_tensors="pt").to(device)).last_hidden_state[0, -1 if last else 0]
            out.append(torch.nn.functional.normalize(hidden.float(), dim=-1))
        return torch.stack(out)

    def f(text, labels, task):
        if task not in known:
            known[task] = embed(labels)
        query = f"Instruct: Given a Korean text, find the category it belongs to\nQuery:{text}" if last else text
        return (embed([query]) @ known[task].T)[0].tolist()
    return f


@torch.inference_mode()
def rivals(a):
    items = [x for x in load_items(a.limit) if x["task"] in ASK]
    for name in a.rivals:
        file = a.out / f"rival_{name.split('/')[1]}.json"
        if file.exists():
            continue
        f = rival(name, a.device)
        z = [f(x["text"], x["options"], x["task"]) for x in items]
        times = {}
        for task in ASK:
            rows = [x for x in items if x["task"] == task][:WARM_UP + TIMED]
            times[task] = milliseconds(lambda k: f(rows[k % len(rows)]["text"], rows[0]["options"], task), a.device)
        write(file, items, [[v] for v in z], times, peak(a.device))
        del f
        clear()


def encoder(a):
    """Fine-tuning with few labels. Learning rate and steps are fixed; three draws of the labelled messages."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    spec = CONFIG["rival_with_labels"]
    tokenizer = AutoTokenizer.from_pretrained(spec["model"])
    items = [x for x in load_items(a.limit) if x["task"] in ASK]
    for task in ASK:
        test = [x for x in items if x["task"] == task]
        for count in spec["labels_per_category"]:
            for seed in (1, 2, 3):
                file = a.out / f"encoder_{task}_{count}_s{seed}.json"
                if file.exists():
                    continue
                torch.manual_seed(seed)
                rng, rows = random.Random(seed), texts(task, "train")
                rng.shuffle(rows)
                data = [r for k in range(len(NAMES[task])) for r in [r for r in rows if r[1] == k][:count]]
                model = AutoModelForSequenceClassification.from_pretrained(spec["model"], num_labels=len(NAMES[task])).to(a.device)
                steps = a.max_steps or 500
                optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
                schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1) / 50, (steps - s) / steps))
                model.train()
                for _ in range(steps):
                    group = rng.sample(data, min(16, len(data)))
                    batch = tokenizer([t for t, _ in group], padding=True, truncation=True, max_length=128, return_tensors="pt").to(a.device)
                    model(**batch, labels=torch.tensor([y for _, y in group], device=a.device)).loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step(), schedule.step(), optimizer.zero_grad()
                model.eval()
                one = lambda t: model(**tokenizer(t, truncation=True, max_length=128, return_tensors="pt").to(a.device)).logits.float().cpu()
                with torch.inference_mode():
                    z = [one(x["text"])[0].tolist() for x in test]
                    times = {task: milliseconds(lambda k: one(test[k % len(test)]["text"]), a.device)}
                write(file, test, [[v] for v in z], times, peak(a.device))
                del model, optimizer
                clear()


def report(a):
    wanted = [f"{n}_{r}_s{s}" for s in a.seeds for n in CONFIG["ours"] for r in CONFIG["readouts"]]
    wanted += [f"{n}_letter_s{s}" for s in a.seeds for n in CONFIG["full_small_models_by_letter"]]
    wanted += [f"rival_{n.split('/')[1]}" for n in CONFIG["rivals_without_labels"]]
    missing = [w for w in wanted if not (a.out / f"{w}.json").exists()]
    if missing:
        raise SystemExit("not finished, nothing is opened: " + ", ".join(missing))
    runs = {}
    for w in wanted:
        runs.setdefault(w.rsplit("_s", 1)[0] if not w.startswith("rival") else w, []).append(json.loads((a.out / f"{w}.json").read_text()))
    right, ms, sizes = {}, {}, None
    for name, parts in runs.items():
        right[name] = {}
        for task in ASK:
            index = [i for i, t in enumerate(parts[0]["task"]) if t == task]
            right[name][task] = 100 * np.mean([[np.mean([int(np.argmax(o)) == d["answer"][i] for o in d["logits"][i]]) for i in index] for d in parts], 0)
        ms[name] = float(np.mean([list(d["ms"].values()) for d in parts]))
        now = [len(v) for v in right[name].values()]
        assert sizes in (None, now), "the messages differ between models"
        sizes = now
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, n, (4000, n)) for n in sizes]

    def gap(x, y):
        d = [right[x][t] - right[y][t] for t in ASK]
        low, high = np.percentile(np.mean([v[i].mean(1) for v, i in zip(d, draws)], 0), [2.5, 97.5])
        return float(np.mean([v.mean() for v in d])), float(low), float(high)

    def ahead(x, y):
        mean, low, high = gap(x, y)
        print(f"{x} minus {y}: {mean:+.1f} ({low:.1f} to {high:.1f}), {ms[x]:.1f} against {ms[y]:.1f} ms")
        return mean >= 3 and low > 0

    for name, r in right.items():
        print(f"{name:38s} {np.mean([v.mean() for v in r.values()]):5.1f} | " + " ".join(f"{t} {v.mean():.1f}" for t, v in r.items()) + f" | {ms[name]:.1f} ms")
    travels = {n: ahead(f"{n}_content", f"{n}_letter") for n in CONFIG["ours"]}
    first = travels["qwen3_1.7B_14"] and travels["qwen3.5_4B_12"]
    second = False
    for n in CONFIG["ours"]:
        x = f"{n}_content"
        small = {"qwen3.5": "qwen3.5_0.8B_24_letter", "qwen3": "qwen3_0.6B_28_letter"}.get(confirm.CONFIG["models"][n]["family"])
        others = [r for r in runs if r.startswith("rival") and ms[r] <= 1.5 * ms[x]] + ([small] if small else [])
        # A family without a full small model here cannot meet the second condition.
        second |= all([ahead(x, r) for r in others]) and small is not None
    print(f"1 repair travels: {first}; 2 useful: {second}")
    print("application section, may be called applied" if first and second else "transfer test only" if first else "application dropped")
    for name, parts in runs.items():
        if name.startswith("rival"):
            continue
        noul, bins, values, gold = [], [], [], []
        for d in parts:
            for t, z, y in zip(d["task"], d["logits"], d["answer"]):
                p = np.mean([np.exp(np.array(o) - max(o)) / np.exp(np.array(o) - max(o)).sum() for o in z], 0)
                if t.startswith("noul"):
                    noul.append((p[1], y))
                elif t == "score":
                    values.append(float(p @ np.arange(6))), gold.append(y)
        p, y = np.array(noul).T
        for k in range(10):
            inside = (p >= k / 10) & ((p < (k + 1) / 10) | (k == 9))
            bins.append(abs(p[inside].mean() - y[inside].mean()) * inside.mean() if inside.any() else 0)
        print(f"{name:38s} noul {100 * np.mean((p > .5) == y):.1f}, calibration error {100 * sum(bins):.1f}; score Pearson {np.corrcoef(values, gold)[0, 1]:.3f}")
    for task in ASK:
        for count in CONFIG["rival_with_labels"]["labels_per_category"]:
            files = sorted(a.out.glob(f"encoder_{task}_{count}_s*.json"))
            scores = [100 * np.mean([int(np.argmax(z[0])) == y for z, y in zip(d["logits"], d["answer"])]) for d in (json.loads(f.read_text()) for f in files)]
            if scores:
                print(f"klue/roberta-base {task}, {count} labels per category: {np.mean(scores):.1f} ({len(scores)} draws)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["ours", "rivals", "encoder", "report"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--seeds", type=int, nargs="+", default=[2, 3])
    p.add_argument("--only", nargs="+", default=CONFIG["ours"] + CONFIG["full_small_models_by_letter"])
    p.add_argument("--rivals", nargs="+", default=CONFIG["rivals_without_labels"], help="one at a time when the disk is small")
    p.add_argument("--limit", type=int, help="messages per task, for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=ROOT / "runs/application")
    p.add_argument("--weights", type=Path, default=ROOT / "runs/confirm_content")
    p.add_argument("--models", type=Path, default=ROOT / "runs/cut_models")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"ours": ours, "rivals": rivals, "encoder": encoder, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
