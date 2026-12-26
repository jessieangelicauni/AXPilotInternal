"""Korean word sense: may the decision read the two mentions of a word directly, inside the model?

    python scripts/run_mention_links.py run --arm link --seed 0
    python scripts/run_mention_links.py report
Data: KoBEST WiC (skt/kobest_v1). Arms and the rule are in configs/mention_links.json.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import run_korean_student as student

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/mention_links.json").read_text())


def encode(tokenizer, row, twice):
    """Token ids, the token positions of both mentions in the last reading, and the closing positions."""
    text, spans = "", []
    for sentence in (row["context_1"], row["context_2"]):
        a, b = sentence.index("["), sentence.index("]")
        spans.append((len(text) + a, len(text) + b - 1))
        text += sentence[:a] + sentence[a + 1:b] + sentence[b + 1:] + "\n"
    if twice:
        spans = [(a + len(text) + 1, b + len(text) + 1) for a, b in spans]
        text = f"{text}\n{text}"
    text += f"\n두 문장에서 '{row['word']}'의 뜻이 같습니까?"
    e = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    words = [[k for k, (u, v) in enumerate(e["offset_mapping"]) if v > a and u < b] for a, b in spans]
    close = tokenizer.encode("\nAnswer:", add_special_tokens=False)
    ids = e["input_ids"] + close
    assert all(words)
    return ids, words, list(range(len(ids) - len(close), len(ids))), int(row["label"])


def load_data(tokenizer, twice):
    folder = student.fetch("skt/kobest_v1", ["wic/train.jsonl", "wic/validation.jsonl"]) / "wic"
    out = {}
    for name in ("train", "validation"):
        rows = [json.loads(line) for line in open(folder / f"{name}.jsonl", encoding="utf-8")]
        good = lambda s: "[" in s and "]" in s and s.index("[") < s.index("]")
        rows = [r for r in rows if good(r["context_1"]) and good(r["context_2"])]
        out[name] = [encode(tokenizer, r, twice) for r in rows]
    random.Random(CONFIG["split_seed"]).shuffle(out["train"])
    return out["train"][:CONFIG["train"]], out["train"][CONFIG["train"]:], out["validation"]


class Compare(torch.nn.Module):
    """Both word states, their difference and their product, through a narrow layer. Starts at zero."""

    def __init__(self, size, out):
        super().__init__()
        self.down = torch.nn.Linear(4 * size, CONFIG["width"])
        self.up = torch.nn.Linear(CONFIG["width"], out)
        torch.nn.init.zeros_(self.up.weight), torch.nn.init.zeros_(self.up.bias)

    def forward(self, a, b):
        a, b = (F.layer_norm(x, x.shape[-1:]) for x in (a, b))
        return self.up(F.gelu(self.down(torch.cat([a, b, (a - b).abs(), a * b], -1))))


class Scorer(torch.nn.Module):
    def __init__(self, model, arm):
        super().__init__()
        size = model.config.get_text_config().hidden_size
        self.arm, self.last, self.extra = arm, torch.nn.Linear(size, 1), []
        torch.nn.init.zeros_(self.last.weight), torch.nn.init.zeros_(self.last.bias)
        self.parts = torch.nn.ModuleList(
            Compare(size, size if arm == "link" else 1) for _ in CONFIG["layers"] if arm != "plain")
        for part, layer in zip(self.parts, CONFIG["layers"]):
            model.model.layers[layer].register_forward_hook(
                lambda module, inputs, output, part=part: self.read(part, output))

    def read(self, part, output):
        hidden = output[0] if isinstance(output, tuple) else output
        rows = torch.arange(len(hidden), device=hidden.device)
        states = hidden.float()
        a, b = ((states * m[..., None]).sum(1) / m.sum(1, keepdim=True) for m in self.masks)
        value = part(a, b)
        if self.arm == "word":
            self.extra.append(value[:, 0])
            return None
        # A row's closing tokens all receive the same comparison, scaled to the size of their own states.
        scale = states[rows[:, None], self.close].detach().pow(2).mean((1, 2), keepdim=True).sqrt()
        hidden = hidden.index_put((rows[:, None], self.close), (value[:, None] * scale).to(hidden.dtype)
                                  .expand(-1, self.close.shape[1], -1), accumulate=True)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    def forward(self, model, group, device):
        ids = torch.zeros(len(group), max(len(g[0]) for g in group), dtype=torch.long, device=device)
        self.masks, self.extra = torch.zeros(2, *ids.shape, device=device), []
        for j, (tokens, words, _, _) in enumerate(group):
            ids[j, :len(tokens)] = torch.tensor(tokens, device=device)
            for k in (0, 1):
                self.masks[k, j, words[k]] = 1
        self.close = torch.tensor([g[2] for g in group], device=device)
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(group), device=device), self.close[:, -1]].float()
        return self.last(F.layer_norm(last, last.shape[-1:]))[:, 0] + sum(self.extra)


def train(scorer, model, data, seed, device, lora, max_steps):
    rng, size, groups = random.Random(seed), CONFIG["batch"], []
    for _ in range(CONFIG["epochs"]):
        epoch = sorted(rng.sample(data, len(data)), key=lambda x: len(x[0]) + rng.random() * 20)
        epoch = [epoch[s:s + size] for s in range(0, len(epoch), size)]
        rng.shuffle(epoch)
        groups += epoch
    groups, new = groups[:max_steps], list(scorer.parameters())
    optimizer = torch.optim.AdamW([{"params": lora, "lr": CONFIG["lr"]}, {"params": new, "lr": CONFIG["part_lr"]}],
                                  weight_decay=0.01)
    warm = max(1, len(groups) // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * s / len(groups))))
    model.train()
    losses, start = [], time.time()
    for step, group in enumerate(groups):
        # Halves keep the memory low; the gradient is that of the whole batch.
        total = 0.0
        for part in (group[:size // 2], group[size // 2:]):
            if part:
                answer = torch.tensor([float(g[3]) for g in part], device=device)
                loss = F.binary_cross_entropy_with_logits(scorer(model, part, device), answer, reduction="sum") / len(group)
                loss.backward()
                total += loss.item()
        if not math.isfinite(total):
            raise RuntimeError(f"loss is not finite at step {step}")
        torch.nn.utils.clip_grad_norm_(lora, 1.0)
        torch.nn.utils.clip_grad_norm_(new, 1.0)
        optimizer.step(), schedule.step(), optimizer.zero_grad(set_to_none=True)
        losses.append(total)
        if step % 50 == 49:
            print(f"step {step + 1}/{len(groups)} loss {np.mean(losses[-50:]):.3f} {time.time() - start:.0f}s", flush=True)
    model.eval()
    return {"steps": len(groups), "seconds": time.time() - start, "losses": losses}


@torch.inference_mode()
def score(scorer, model, data, device):
    order, out = sorted(range(len(data)), key=lambda i: len(data[i][0])), [0.0] * len(data)
    for s in range(0, len(order), 32):
        part = order[s:s + 32]
        for i, z in zip(part, scorer(model, [data[i] for i in part], device).tolist()):
            out[i] = z
    return out


def report(folder):
    right = {}
    for f in sorted(folder.glob("*_s*.json")):
        d = json.loads(f.read_text())
        v = {n: (np.array(d[n]["logits"]) > 0) == np.array(d[n]["answer"]) for n in ("held_out", "validation")}
        right[f.stem] = np.concatenate(list(v.values())).astype(float)
        print(f"{f.stem:10s} all {right[f.stem].mean():.3f} | held-out {v['held_out'].mean():.3f} "
              f"validation {v['validation'].mean():.3f} | {d['training']['seconds']:.0f}s, last losses {np.mean(d['training']['losses'][-50:]):.3f}")
    rng = np.random.default_rng(0)
    for a, b in (("link", "word"), ("link", "plain"), ("word", "plain")):
        if f"{a}_s0" in right and f"{b}_s0" in right:
            v = right[f"{a}_s0"] - right[f"{b}_s0"]
            low, high = np.percentile(v[rng.integers(0, len(v), (4000, len(v)))].mean(1), [2.5, 97.5])
            print(f"{a} minus {b}: {v.mean():+.3f} ({low:+.3f} to {high:+.3f})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--arm", choices=list(CONFIG["arms"]), default="link")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default=CONFIG["model"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--out", type=Path, default=ROOT / "runs/mention_links")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.command == "report":
        return report(a.out)
    result_file = a.out / f"{a.arm}_s{a.seed}.json"
    if result_file.exists():
        return print(f"{result_file} exists, skipped")
    torch.manual_seed(a.seed)
    model, tokenizer, _ = student.load_model(a.model, a.device)
    data, held, validation = (x[:a.limit] for x in load_data(tokenizer, a.arm != "plain"))
    lora, _ = student.base.add_lora(model)
    scorer = Scorer(model, a.arm).to(a.device)
    print(f"{a.arm}: {len(data)} training, {len(held)} held-out, {len(validation)} validation, "
          f"{sum(v.numel() for v in scorer.parameters()):,} new parameters", flush=True)
    result = {"training": train(scorer, model, data, a.seed, a.device, lora, None)}
    for name, rows in (("held_out", held), ("validation", validation)):
        result[name] = {"answer": [r[3] for r in rows], "logits": score(scorer, model, rows, a.device)}
    if a.device == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    result_file.write_text(json.dumps(result))
    print(f"wrote {result_file}")


if __name__ == "__main__":
    main()
