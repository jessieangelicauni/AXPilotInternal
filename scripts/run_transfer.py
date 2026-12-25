"""Tune Qwen3.5-0.8B on one Korean dataset and test it on every dataset, its own and the matched one included.

Public data: KLUE NLI, YNAT and STS; KorNLI and KorSTS; SIB-200 Korean.
    python scripts/run_transfer.py run        all runs of configs/transfer.json, finished ones are skipped
    python scripts/run_transfer.py report
"""
import argparse
import csv
import json
import math
import random
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import run_korean_student as student
import run_lora_baseline as base

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/transfer.json").read_text())
base.CONFIG.update(rank=CONFIG["rank"], alpha=CONFIG["alpha"])
SETS = [d for pair in CONFIG["skills"].values() for d in pair]
NLI = ["함의", "중립", "모순"]
NEWS = ["IT과학", "경제", "사회", "생활문화", "세계", "스포츠", "정치"]
SIB = {"science/technology": "과학기술", "travel": "여행", "politics": "정치", "sports": "스포츠",
       "health": "건강", "entertainment": "연예", "geography": "지리"}
STS_URL = "https://raw.githubusercontent.com/kakaobrain/kor-nlu-datasets/master/KorSTS/sts-{}.tsv"


def read(repo, *files):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    paths = [hf_hub_download(repo, f, repo_type="dataset") for f in files]
    return [r for p in paths for r in (pd.read_parquet(p) if p.endswith("parquet") else pd.read_csv(p, sep="\t")).to_dict("records")]


def rows(name, part):
    """(text, instruction, options, answer index) for one dataset and split."""
    test = part == "test"
    if name in ("klue_nli", "kornli"):
        file = ("nli/validation" if test else "nli/train") if name == "klue_nli" else ("xnli/test" if test else "multi_nli/train")
        data = read("klue/klue" if name == "klue_nli" else "kakaobrain/kor_nli", f"{file}-00000-of-00001.parquet")
        return [(f"전제: {r['premise']}\n가설: {r['hypothesis']}", "전제와 가설의 관계를 고르세요.", NLI, int(r["label"]))
                for r in data if int(r["label"]) in (0, 1, 2)]
    if name == "ynat":
        data = read("klue/klue", f"ynat/{'validation' if test else 'train'}-00000-of-00001.parquet")
        return [(r["title"], "이 기사 제목의 주제를 고르세요.", NEWS, int(r["label"])) for r in data]
    if name == "sib200":
        data = read("Davlan/sib200", *[f"data/kor_Hang/{s}.tsv" for s in (("dev", "test") if test else ("train",))])
        return [(r["text"], "이 글의 주제를 고르세요.", list(SIB.values()), list(SIB).index(r["category"])) for r in data]
    ask = "두 문장의 의미가 같습니까?"
    if name == "klue_sts":
        data = read("klue/klue", f"sts/{'validation' if test else 'train'}-00000-of-00001.parquet")
        return [(f"문장 1: {r['sentence1']}\n문장 2: {r['sentence2']}", ask, ["아니오", "예"], int(r["labels"]["binary-label"])) for r in data]
    text = urllib.request.urlopen(STS_URL.format(part), timeout=60).read().decode("utf-8")
    data = csv.DictReader(text.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE)
    return [(f"문장 1: {r['sentence1']}\n문장 2: {r['sentence2']}", ask, ["아니오", "예"], int(float(r["score"]) >= 3))
            for r in data if r.get("sentence2") and r.get("score")]


def load(tokenizer):
    data = {}
    for name in SETS:
        test = rows(name, "test")
        random.Random(f"{CONFIG['split_seed']}-{name}-test").shuffle(test)
        data[name, "test"] = [r for r in test if len(student.encode(tokenizer, *r[:3])) <= CONFIG["max_tokens"]][:CONFIG["test_max"]]
    held = {r[0] for name in SETS for r in data[name, "test"]}
    for name in SETS:
        train, seen = rows(name, "train"), set(held)
        random.Random(f"{CONFIG['split_seed']}-{name}-train").shuffle(train)
        kept = []
        for r in train:
            if r[0] not in seen and len(student.encode(tokenizer, *r[:3])) <= CONFIG["max_tokens"]:
                seen.add(r[0])
                kept.append(r)
        data[name, "train"] = kept[:CONFIG["train"][name]]
    return data


@torch.inference_mode()
def score(model, head, tokenizer, items, device):
    ids = [student.encode(tokenizer, *r[:3]) for r in items]
    out, order = [None] * len(ids), sorted(range(len(ids)), key=lambda i: len(ids[i]))
    for s in range(0, len(order), 16):
        part = order[s:s + 16]
        for i, z in zip(part, student.logits(model, head, [ids[i] for i in part], device).tolist()):
            out[i] = z[:len(items[i][2])]
    return out


def train(model, head, tokenizer, items, seed, device, params):
    rng, epoch, batch = random.Random(seed), [], CONFIG["batch"]
    for text, ask, options, answer in rng.sample(items, len(items)):
        order = rng.sample(range(len(options)), len(options))
        epoch.append((student.encode(tokenizer, text, ask, [options[k] for k in order]), order.index(answer), len(options)))
    epoch.sort(key=lambda r: len(r[0]) + rng.random() * 20)
    groups = [epoch[s:s + batch] for s in range(0, len(epoch), batch)]
    rng.shuffle(groups)
    optimizer = torch.optim.AdamW(params, lr=CONFIG["lr"], weight_decay=0.01)
    warm = max(1, len(groups) // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * s / len(groups))))
    model.train()
    losses = []
    for group in groups:
        z = student.logits(model, head, [g[0] for g in group], device)[:, :group[0][2]]
        loss = F.cross_entropy(z, torch.tensor([g[1] for g in group], device=device))
        if not torch.isfinite(loss):
            raise RuntimeError("loss is not finite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step(), schedule.step(), optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())
    model.eval()
    return losses


def report(folder):
    runs = {f.stem: json.loads(f.read_text()) for f in folder.glob("*.json")}
    seeds, rng = CONFIG["seeds"], np.random.default_rng(0)
    truth = {d: np.array(runs["none"][d]["answer"]) for d in SETS}
    right = lambda run, d: (np.array([np.argmax(z) for z in runs[run][d]["logits"]]) == truth[d]).astype(float)
    gain = {(a, d): np.mean([right(f"{a}_s{s}", d) for s in seeds], 0) - right("none", d) for a in SETS for d in SETS}
    draw = {d: rng.integers(0, len(truth[d]), (4000, len(truth[d]))) for d in SETS}
    boot = {k: v[draw[k[1]]].mean(1) for k, v in gain.items()}
    show = lambda m, b: f"{m:+.3f} ({np.percentile(b, 2.5):+.3f} to {np.percentile(b, 97.5):+.3f})"
    print("test set   ", " ".join(f"{d:>9s}" for d in SETS))
    print("untrained  ", " ".join(f"{right('none', d).mean():9.3f}" for d in SETS))
    for a in SETS:
        print(f"{a:11s}", " ".join(f"{gain[a, d].mean():+9.3f}" for d in SETS))
    total = []
    for skill, (a, b) in CONFIG["skills"].items():
        pick = lambda x, y: (np.mean([gain[k].mean() for k in (x, y)]), np.mean([boot[k] for k in (x, y)], 0))
        own, cross = pick((a, a), (b, b)), pick((a, b), (b, a))
        total.append((own, cross))
        print(f"{skill}: own {show(*own)} cross {show(*cross)} own minus cross {show(own[0] - cross[0], own[1] - cross[1])}")
        for s in seeds:
            one = lambda t, d: right(f"{t}_s{s}", d).mean() - right("none", d).mean()
            print(f"   seed {s}: own {(one(a, a) + one(b, b)) / 2:+.3f} cross {(one(a, b) + one(b, a)) / 2:+.3f}")
    own, cross = ((np.mean([t[i][0] for t in total]), np.mean([t[i][1] for t in total], 0)) for i in (0, 1))
    print(f"all skills: own {show(*own)} cross {show(*cross)} own minus cross {show(own[0] - cross[0], own[1] - cross[1])}")
    print(f"transfer share {show(cross[0] / own[0], cross[1] / own[1])}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--model", default=CONFIG["model"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--out", type=Path, default=ROOT / "runs/transfer")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.command == "report":
        return report(a.out)
    model, tokenizer, head = student.load_model(a.model, a.device, codes="ABCDEFG")
    data = load(tokenizer)
    if a.limit:
        data = {k: v[:a.limit] for k, v in data.items()}
    print({f"{d}-{s}": len(v) for (d, s), v in data.items()}, flush=True)
    params = None
    for name, seed in [("none", None)] + [(d, s) for s in CONFIG["seeds"] for d in SETS]:
        target = a.out / (f"{name}_s{seed}.json" if seed is not None else "none.json")
        if target.exists():
            print(f"{target.name} exists, skipped")
            continue
        start, result = time.time(), {}
        if seed is not None:
            torch.manual_seed(seed)
            if params is None:
                params, _ = base.add_lora(model)
            for module in model.modules():
                if isinstance(module, base.LoRA):
                    torch.nn.init.kaiming_uniform_(module.a, a=math.sqrt(5))
                    torch.nn.init.zeros_(module.b)
            result["losses"] = train(model, head, tokenizer, data[name, "train"], seed, a.device, params)
        elif params is not None:
            raise RuntimeError("the untrained model must be scored before LoRA is added")
        for d in SETS:
            result[d] = {"answer": [r[3] for r in data[d, "test"]], "logits": score(model, head, tokenizer, data[d, "test"], a.device)}
        target.write_text(json.dumps(result))
        print(f"{target.name} done in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
