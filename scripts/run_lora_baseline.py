"""Ordinary LoRA on Qwen3.5: does it shrink the Korean-English accuracy gap?

Public data only: MMLU (cais/mmlu), its Korean translation (openai/MMMLU) and Belebele.
    python scripts/run_lora_baseline.py speed
    python scripts/run_lora_baseline.py run --arm ko --seed 0     arms: none, ko, en, both
    python scripts/run_lora_baseline.py report
The rule and the split settings are in configs/lora_baseline.json.
"""
import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/lora_baseline.json").read_text())
PROMPT = {
    "en": "Answer the question by choosing one option.\n\n{}\nA. {}\nB. {}\nC. {}\nD. {}\n\nReply with one letter only.",
    "ko": "다음 질문에 맞는 답을 하나 고르세요.\n\n{}\nA. {}\nB. {}\nC. {}\nD. {}\n\n기호 하나로만 답하세요.",
}
LAYERS = re.compile(r"\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|out_proj|gate_proj|up_proj|down_proj)$")


class LoRA(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        delta = F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))
        return self.base(x) + self.scale * delta


def add_lora(model):
    model.requires_grad_(False)
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and LAYERS.search(n)]
    for name in names:
        parent, child = name.rsplit(".", 1)
        parent = model.get_submodule(parent)
        setattr(parent, child, LoRA(getattr(parent, child), CONFIG["rank"], CONFIG["alpha"]))
    return [p for p in model.parameters() if p.requires_grad], len(names)


def load_data(mmlu, mmmlu):
    import pandas as pd
    from huggingface_hub import hf_hub_download

    mmlu = mmlu or hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset")
    mmmlu = mmmlu or hf_hub_download("openai/MMMLU", "test/mmlu_KO-KR.csv", repo_type="dataset")
    en, ko = pd.read_parquet(mmlu), pd.read_csv(mmmlu, keep_default_na=False)
    assert len(en) == len(ko) == 14042
    items, texts = [], set()
    for i in range(len(en)):
        answer = int(en.answer[i])
        key = " ".join([en.question[i], *en.choices[i]]).lower()
        if "ABCD"[answer] != ko.Answer[i].strip() or key in texts:
            continue
        texts.add(key)
        items.append({"id": i, "answer": answer, "en": [en.question[i], *en.choices[i]],
                      "ko": [ko.Question[i], *[str(ko[c][i]) for c in "ABCD"]]})
    return items


def encode(tokenizer, language, fields):
    text = tokenizer.apply_chat_template([{"role": "user", "content": PROMPT[language].format(*fields)}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tokenizer(text, add_special_tokens=False).input_ids


def split_items(items, tokenizer):
    """Test and reserve hold only questions never scored in earlier experiments."""
    kept = [x for x in items if max(len(encode(tokenizer, l, x[l])) for l in ("en", "ko")) <= CONFIG["max_tokens"]]
    random.Random(CONFIG["split_seed"]).shuffle(kept)
    seen = set(CONFIG["seen_rows"])
    fresh, old = [x for x in kept if x["id"] not in seen], [x for x in kept if x["id"] in seen]
    t, r, d = CONFIG["test"], CONFIG["reserve"], CONFIG["dev"]
    return {"test": fresh[:t], "reserve": fresh[t:t + r], "dev": old[:d], "train": old[d:] + fresh[t + r:]}


def logits(model, rows, letters, device):
    """Right padding is safe: every layer reads left to right and the last real token is used."""
    length = torch.tensor([len(r) for r in rows], device=device)
    ids = torch.zeros(len(rows), int(length.max()), dtype=torch.long, device=device)
    for j, r in enumerate(rows):
        ids[j, :len(r)] = torch.tensor(r, device=device)
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    return model.lm_head(hidden[torch.arange(len(rows), device=device), length - 1])[:, letters].float()


@torch.inference_mode()
def score(model, tokenizer, items, letters, device, batch):
    out = {}
    for language in ("en", "ko"):
        rows = [encode(tokenizer, language, x[language]) for x in items]
        order, scores = sorted(range(len(rows)), key=lambda j: len(rows[j])), [None] * len(rows)
        for s in range(0, len(order), batch):
            part = order[s:s + batch]
            for j, v in zip(part, logits(model, [rows[j] for j in part], letters, device).tolist()):
                scores[j] = v
        out[language] = scores
    return out


def train(model, tokenizer, items, arm, seed, letters, device, params, max_steps=None):
    rng, batch = random.Random(seed), CONFIG["batch"]
    rows = []
    for _ in range(CONFIG["epochs"]):
        epoch = []
        for j, x in enumerate(rng.sample(items, len(items))):
            language = arm if arm != "both" else ("en", "ko")[j % 2]
            order = rng.sample(range(4), 4)
            fields = [x[language][0], *[x[language][1 + k] for k in order]]
            epoch.append((encode(tokenizer, language, fields), order.index(x["answer"])))
        # Similar lengths together, in random batch order, so little time goes to padding.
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
    losses, start, tokens = [], time.time(), 0
    for step, group in enumerate(rows):
        loss = F.cross_entropy(logits(model, [g[0] for g in group], letters, device),
                               torch.tensor([g[1] for g in group], device=device))
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss is not finite at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step(), schedule.step(), optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())
        tokens += sum(len(g[0]) for g in group)
        if step % 50 == 49:
            print(f"step {step + 1}/{len(rows)} loss {np.mean(losses[-50:]):.3f} {time.time() - start:.0f}s", flush=True)
    model.eval()
    return {"steps": len(rows), "seconds": time.time() - start, "tokens": tokens, "losses": losses}


def report(folder):
    files = sorted(folder.glob("*_s*.json"))
    data = {f.stem: json.loads(f.read_text()) for f in files}
    base, rng = data["none_s0"], np.random.default_rng(0)
    right = lambda d, l: (np.array(d["test"][l]).argmax(1) == np.array(d["answers"])).astype(float)
    n = len(base["answers"])
    draw = rng.integers(0, n, (5000, n))
    ci = lambda v: f"{v.mean():+.3f} ({np.percentile(v[draw].mean(1), 2.5):+.3f} to {np.percentile(v[draw].mean(1), 97.5):+.3f})"
    print(f"{n} test questions")
    print(f"{'none':8s} en {right(base, 'en').mean():.3f} ko {right(base, 'ko').mean():.3f}")
    for arm in ("ko", "en", "both"):
        runs = [d for name, d in data.items() if name.startswith(arm + "_s")]
        if not runs:
            continue
        en, ko = (np.mean([right(d, l) for d in runs], axis=0) for l in ("en", "ko"))
        shrink = (right(base, "en") - right(base, "ko")) - (en - ko)
        print(f"{arm:8s} en {en.mean():.3f} ko {ko.mean():.3f} seeds {len(runs)} | ko gain {ci(ko - right(base, 'ko'))} "
              f"| en gain {ci(en - right(base, 'en'))} | gap shrinks {ci(shrink)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["speed", "run", "report"])
    p.add_argument("--arm", choices=["none", "ko", "en", "both"], default="ko")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default=CONFIG["model"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--mmlu")
    p.add_argument("--mmmlu")
    p.add_argument("--out", type=Path, default=ROOT / "runs/lora_baseline")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--limit-eval", type=int)
    p.add_argument("--lr", type=float, default=CONFIG["lr"])
    p.add_argument("--dev-only", action="store_true", help="for choosing the learning rate; never opens the test split")
    a = p.parse_args()
    CONFIG["lr"] = a.lr
    a.out.mkdir(parents=True, exist_ok=True)
    if a.command == "report":
        return report(a.out)
    target = a.out / f"{a.arm}_s{a.seed}.json"
    if a.command == "run" and target.exists():
        return print(f"{target} exists, skipped")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(a.seed)
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()
    letters = [tokenizer.encode(x, add_special_tokens=False)[0] for x in "ABCD"]
    parts = split_items(load_data(a.mmlu, a.mmmlu), tokenizer)
    print({k: len(v) for k, v in parts.items()}, flush=True)
    result = {"arm": a.arm, "seed": a.seed, "lr": a.lr}
    speed = a.command == "speed"
    if a.arm != "none" or speed:
        params, count = add_lora(model)
        print(f"LoRA on {count} layers, {sum(x.numel() for x in params):,} parameters", flush=True)
        result["train"] = train(model, tokenizer, parts["train"], a.arm, a.seed, letters, a.device, params,
                                60 if speed else a.max_steps)
    if speed:
        t = result["train"]
        full = math.ceil(len(parts["train"]) / CONFIG["batch"])
        peak = torch.cuda.max_memory_allocated() / 2**30 if a.device == "cuda" else float("nan")
        start = time.time()
        score(model, tokenizer, parts["dev"][:200], letters, a.device, 16)
        test = (time.time() - start) * CONFIG["test"] / 200
        return print(f"{t['tokens'] / t['seconds']:.0f} training tokens/s, peak {peak:.2f} GiB, one arm: "
                     f"{full * t['seconds'] / t['steps'] / 60:.0f} min training + {test / 60:.0f} min test")
    for name in ("dev",) if a.dev_only else ("dev", "test"):
        items = parts[name][:a.limit_eval]
        result[name] = score(model, tokenizer, items, letters, a.device, 16)
        if name == "dev":
            truth = np.array([x["answer"] for x in items])
            print("dev accuracy", {l: round(float((np.array(v).argmax(1) == truth).mean()), 3) for l, v in result[name].items()})
        if name == "test":
            result["answers"], result["ids"] = [x["answer"] for x in items], [x["id"] for x in items]
    if a.arm != "none" and not a.dev_only:
        torch.save({n: v.detach().cpu() for n, v in model.named_parameters() if v.requires_grad}, target.with_suffix(".pt"))
    target.write_text(json.dumps(result))
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
