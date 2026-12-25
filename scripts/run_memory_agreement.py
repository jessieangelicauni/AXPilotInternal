"""Does the question's Gated DeltaNet memory help score an option directly?

Each option is read alone after the question. In every Gated DeltaNet layer the keys of the option tokens
query the memory as the question left it. The recalled values are compared with the values the option
itself brings, and the match is added to the usual last-token score.

    python scripts/run_memory_agreement.py run --arm agree --seed 0
    python scripts/run_memory_agreement.py report
Arms, data and the rule are in configs/memory_agreement.json.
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
import transformers.models.qwen3_5.modeling_qwen3_5 as modeling

import run_korean_student as student

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/memory_agreement.json").read_text())
TASKS = student.TASKS


def load_data(tokenizer):
    """The student study's training rows, then the next unused rows of the same files."""
    train = student.load_split("train", tokenizer)
    wanted, original = student.CONFIG["train"], student.CONFIG
    # KMMLU rows after the training rows were the student study's dev split, so they are skipped too.
    used = {t: wanted[t] + (original["dev"][t] if t == "kmmlu" else 0) for t in TASKS}
    student.CONFIG = {**original, "train": {t: used[t] + CONFIG["screen"][t] for t in TASKS}}
    more = student.load_split("train", tokenizer)
    student.CONFIG = original
    screen = [x for x in more if int(x["id"].rsplit("-", 1)[1]) >= used[x["task"]]]
    text = lambda x: "|".join([x["text"], x["ask"], *x["options"]])
    assert not {text(x) for x in train} & {text(x) for x in screen}
    return train, screen


class Recorder:
    """Wraps the Gated DeltaNet kernel and collects the match features of one forward pass."""

    def __init__(self, kind):
        self.kind, self.question, self.option, self.features = kind, None, None, []
        self.kernel = modeling.torch_chunk_gated_delta_rule
        modeling.torch_chunk_gated_delta_rule = self
        self.active = False

    def __call__(self, query, key, value, g, beta, **kwargs):
        if self.active:
            self.features.append(self.match(key, value, g, beta))
        return self.kernel(query, key, value, g=g, beta=beta, **kwargs)

    def match(self, key, value, g, beta):
        question, option = self.question[..., None], self.option[..., None]
        if self.kind == "mean":
            weight = beta.float() * question
            recall = (weight[..., None] * value.float()).sum(1, keepdim=True)
        else:
            # No write and no decay after the question: every later token reads the question's memory.
            recall, _ = self.kernel(key, key, value, g=g * question, beta=beta * question.to(beta.dtype),
                                    initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True)
        same = F.normalize(recall.float(), dim=-1, eps=1e-6) * F.normalize(value.float(), dim=-1, eps=1e-6)
        weight = beta.float() * option
        weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-6)
        return (weight[..., None] * same).sum(1)  # rows, heads, value dimensions


class Scorer(torch.nn.Module):
    def __init__(self, config, arm):
        super().__init__()
        self.arm = arm
        self.last = torch.nn.Parameter(torch.zeros(config.hidden_size))
        layers = sum(t == "linear_attention" for t in config.layer_types)
        if arm != "alone":
            size = 1 if arm == "agree" else config.linear_value_head_dim
            self.weight = torch.nn.Parameter(torch.zeros(layers, config.linear_num_value_heads, size))
        self.recorder = None if arm == "alone" else Recorder("mean" if arm == "mean_metric" else "memory")

    def forward(self, model, rows, device):
        """rows: (question tokens, option tokens). Right padding is safe, every layer reads left to right."""
        ids = torch.zeros(len(rows), max(len(q) + len(o) for q, o in rows), dtype=torch.long, device=device)
        question, option = torch.zeros_like(ids, dtype=torch.bool), torch.zeros_like(ids, dtype=torch.bool)
        for j, (q, o) in enumerate(rows):
            ids[j, :len(q) + len(o)] = torch.tensor(q + o, device=device)
            question[j, :len(q)] = True
            option[j, len(q):len(q) + len(o)] = True
        if self.recorder:
            self.recorder.question, self.recorder.option, self.recorder.features = question, option, []
            self.recorder.active = True
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        end = torch.tensor([len(q) + len(o) - 1 for q, o in rows], device=device)
        last = hidden[torch.arange(len(rows), device=device), end].float()
        z = F.layer_norm(last, last.shape[-1:]) @ self.last
        if self.recorder:
            self.recorder.active = False
            assert len(self.recorder.features) == len(self.weight)
            z = z + (torch.stack(self.recorder.features, 1) * self.weight).sum((1, 2, 3))
        return z


def encode(tokenizer, x):
    tokens = lambda s: tokenizer.encode(s, add_special_tokens=False)
    question = tokens(f"{x['text']}\n\n") + tokens(f"{x['ask']}\nAnswer:")
    return [(question, tokens(f" {o}\n")) for o in x["options"]]


def chunks(items, limit):
    """Groups of whole questions whose padded size stays under the limit. items: (key, rows)."""
    part, longest, count = [], 0, 0
    for item in items:
        long = max(longest, *(len(q) + len(o) for q, o in item[1]))
        if part and long * (count + len(item[1])) > limit:
            yield part
            part, long, count = [], max(len(q) + len(o) for q, o in item[1]), 0
        part.append(item)
        longest, count = long, count + len(item[1])
    if part:
        yield part


def option_logits(scorer, model, part, device):
    z = scorer(model, [r for _, rows in part for r in rows], device)
    return z.split([len(rows) for _, rows in part])


def train(scorer, model, tokenizer, items, seed, device, lora, max_steps):
    rng, size = random.Random(seed), CONFIG["batch"]
    epoch = [(x["answer"], encode(tokenizer, x)) for x in rng.sample(items, len(items))]
    epoch.sort(key=lambda r: max(len(q) + len(o) for q, o in r[1]) + rng.random() * 20)
    groups = [epoch[s:s + size] for s in range(0, len(epoch), size)]
    rng.shuffle(groups)
    groups, extra = groups[:max_steps], list(scorer.parameters())
    optimizer = torch.optim.AdamW([{"params": lora, "lr": CONFIG["lr"]}, {"params": extra, "lr": CONFIG["head_lr"]}],
                                  weight_decay=0.01)
    warm = max(1, len(groups) // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * s / len(groups))))
    model.train()
    losses, start = [], time.time()
    for step, group in enumerate(groups):
        total = 0.0
        for part in chunks(group, CONFIG["train_tokens"]):
            z = option_logits(scorer, model, part, device)
            loss = sum(F.cross_entropy(v[None], torch.tensor([a], device=device)) for v, (a, _) in zip(z, part)) / len(group)
            loss.backward()
            total += loss.item()
        if not math.isfinite(total):
            raise RuntimeError(f"loss is not finite at step {step}")
        torch.nn.utils.clip_grad_norm_(lora, 1.0)
        torch.nn.utils.clip_grad_norm_(extra, 1.0)
        optimizer.step(), schedule.step(), optimizer.zero_grad(set_to_none=True)
        losses.append(total)
        if step % 50 == 49:
            print(f"step {step + 1}/{len(groups)} loss {np.mean(losses[-50:]):.3f} {time.time() - start:.0f}s", flush=True)
    model.eval()
    return {"steps": len(groups), "seconds": time.time() - start, "losses": losses}


@torch.inference_mode()
def score(scorer, model, tokenizer, items, device):
    data = sorted(((j, encode(tokenizer, x)) for j, x in enumerate(items)),
                  key=lambda r: max(len(q) + len(o) for q, o in r[1]))
    out = [None] * len(items)
    for part in chunks(data, CONFIG["score_tokens"]):
        for (j, _), v in zip(part, option_logits(scorer, model, part, device)):
            out[j] = [v.tolist()]
    return out


def report(folder):
    runs = {f.stem: json.loads(f.read_text()) for f in sorted(folder.glob("*_s*.json"))}
    first = next(iter(runs.values()))
    groups = [np.flatnonzero(np.array(first["task"]) == t) for t in TASKS]
    rng = np.random.default_rng(0)
    draws = [g[rng.integers(0, len(g), (4000, len(g)))] for g in groups]
    right, arms = {}, {}
    for name, d in runs.items():
        assert d["id"] == first["id"]
        right[name] = np.array([np.mean([int(np.argmax(o)) == a for o in v]) for v, a in zip(d["logits"], d["answer"])])
        arms.setdefault(name.rsplit("_s", 1)[0], {})[name.rsplit("_s", 1)[1]] = right[name]
        print(f"{name:16s} {np.mean([right[name][g].mean() for g in groups]):.3f} | "
              + " ".join(f"{t} {right[name][g].mean():.3f}" for t, g in zip(TASKS, groups))
              + f" | {d['training']['seconds']:.0f}s")
    for design in ("agree", "agree_metric"):
        for rival in ("joint", "alone", "mean_metric"):
            seeds = sorted(set(arms.get(design, {})) & set(arms.get(rival, {})))
            if seeds:
                v = np.mean([arms[design][s] - arms[rival][s] for s in seeds], 0)
                low, high = np.percentile(np.mean([v[d].mean(1) for d in draws], 0), [2.5, 97.5])
                print(f"{design} minus {rival}: {np.mean([v[g].mean() for g in groups]):+.3f} ({low:+.3f} to {high:+.3f}), seeds {seeds}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--arm", choices=list(CONFIG["arms"]), default="agree")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default=CONFIG["model"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=ROOT / "runs/memory_agreement")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.command == "report":
        return report(a.out)
    result_file = a.out / f"{a.arm}_s{a.seed}.json"
    if result_file.exists():
        return print(f"{result_file} exists, skipped")
    torch.manual_seed(a.seed)
    model, tokenizer, head = student.load_model(a.model, a.device)
    data, screen = load_data(tokenizer)
    if a.limit:
        data, screen = (v[::max(1, len(v) // a.limit)] for v in (data, screen))
    lora, _ = student.base.add_lora(model)
    print(f"{a.arm}: {len(data)} training, {len(screen)} screen questions", flush=True)
    if a.arm == "joint":
        training = student.train(model, head, tokenizer, data, "label", a.seed, {}, a.device, lora, a.max_steps)
        z = student.score(model, head, tokenizer, screen, a.device, 16)
    else:
        scorer = Scorer(model.config.get_text_config(), a.arm).to(a.device)
        print(f"{sum(v.numel() for v in scorer.parameters()):,} new parameters", flush=True)
        training = train(scorer, model, tokenizer, data, a.seed, a.device, lora, a.max_steps)
        z = score(scorer, model, tokenizer, screen, a.device)
        torch.save(scorer.state_dict(), result_file.with_suffix(".pt"))
    result_file.write_text(json.dumps({**{k: [x[k] for x in screen] for k in ("id", "task", "answer")},
                                       "logits": z, "training": training}))
    print(f"wrote {result_file}")


if __name__ == "__main__":
    main()
