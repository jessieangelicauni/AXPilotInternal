"""Can options be compared inside a Gated DeltaNet model without their order mattering?

Each option is read alone after the question. In every Gated DeltaNet layer the closing tokens of an option
also read the memories that the other options wrote on their own, summed, through a gate that starts at zero.
A sum has no order, so reordering the options cannot change the answer.

    python scripts/run_rival_memory.py check                    gradients of the fast kernel's final memory
    python scripts/run_rival_memory.py run --arm rival --seed 0
    python scripts/run_rival_memory.py report
Arms, data and the rule are in configs/rival_memory.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers.models.qwen3_5.modeling_qwen3_5 as modeling

import run_korean_student as student
import run_memory_agreement as base

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/rival_memory.json").read_text())
TASKS = student.TASKS


def load_data(tokenizer):
    train = student.load_split("train", tokenizer)
    original = student.CONFIG
    start = {t: original["train"][t] + CONFIG["skip_after_train"][t] for t in TASKS}
    student.CONFIG = {**original, "train": {t: start[t] + CONFIG["screen"][t] for t in TASKS}}
    more = student.load_split("train", tokenizer)
    student.CONFIG = original
    screen = [x for x in more if int(x["id"].rsplit("-", 1)[1]) >= start[x["task"]]]
    print({t: sum(x["task"] == t for x in screen) for t in TASKS}, flush=True)
    return train, screen


def encode(tokenizer, x):
    """All options of a question share one question list; Scorer uses that to tell rivals apart."""
    tokens = lambda s: tokenizer.encode(s, add_special_tokens=False)
    question, close = tokens(f"{x['text']}\n\n") + tokens(f"{x['ask']}\n"), tokens("\nAnswer:")
    return [(question, tokens(f"- {o}") + close) for o in x["options"]]


class RivalMemory:
    """Wraps the Gated DeltaNet kernel. The gates and the current batch are set by Scorer."""

    def __init__(self, model):
        self.kernel, self.layer, self.gate = modeling.torch_chunk_gated_delta_rule, None, None
        modeling.torch_chunk_gated_delta_rule = self
        modules = [m for m in model.modules() if isinstance(m, modeling.Qwen3_5GatedDeltaNet)]
        for number, module in enumerate(modules):
            # The hook also fires when checkpointing repeats a layer, so the right gate is always used.
            module.register_forward_pre_hook(lambda m, inputs, number=number: setattr(self, "layer", number))
        self.shape = (len(modules), modules[0].num_v_heads)

    def __call__(self, query, key, value, g, beta, **kwargs):
        out, state = self.kernel(query, key, value, g=g, beta=beta, **kwargs)
        # Memory each option writes on its own: nothing outside the option is written or decays.
        option = self.option[..., None]
        _, own = self.kernel(key, key, value, g=g * option, beta=beta * option.to(beta.dtype), initial_state=None,
                             output_final_state=True, use_qk_l2norm_in_kernel=True)
        own = own.float()
        total = torch.zeros(len(self.count), *own.shape[1:], device=own.device).index_add(0, self.group, own)
        rivals = (total[self.group] - own) / (self.count[self.group] - 1).view(-1, 1, 1, 1)
        rows = torch.arange(len(query), device=query.device)[:, None]
        q = query[rows, self.close].float()
        q = q / (q.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt() / q.shape[-1] ** 0.5
        q = q.repeat_interleave(own.shape[1] // q.shape[2], dim=2)
        read = torch.einsum("bthk,bhkv->bthv", q, rivals) * (CONFIG["gate_scale"] * self.gate[self.layer])[None, None, :, None]
        return out.index_put((rows, self.close), read.to(out.dtype), accumulate=True), state


class Late(torch.nn.Module):
    """Compares the final vectors of the options of one question."""

    def __init__(self, size, width=128):
        super().__init__()
        self.down = torch.nn.Linear(size, width)
        self.block = torch.nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.up = torch.nn.Linear(width, 1)
        torch.nn.init.zeros_(self.up.weight), torch.nn.init.zeros_(self.up.bias)

    def forward(self, x, sizes):
        return torch.cat([self.up(self.block(self.down(v)[None])[0])[:, 0] for v in x.split(sizes)])


class Scorer(torch.nn.Module):
    def __init__(self, model, arm):
        super().__init__()
        size = model.config.get_text_config().hidden_size
        self.last = torch.nn.Parameter(torch.zeros(size))
        self.late = Late(size) if arm == "late" else None
        self.memory = None
        if arm == "rival":
            self.memory = RivalMemory(model)
            self.gate = torch.nn.Parameter(torch.zeros(self.memory.shape))
            model.gradient_checkpointing_enable({"use_reentrant": False})

    def forward(self, model, rows, device):
        """Right padding is safe, every layer reads left to right."""
        ids = torch.zeros(len(rows), max(len(q) + len(o) for q, o in rows), dtype=torch.long, device=device)
        option = torch.zeros_like(ids, dtype=torch.bool)
        sizes, before = [], None
        for j, (q, o) in enumerate(rows):
            ids[j, :len(q) + len(o)] = torch.tensor(q + o, device=device)
            option[j, len(q):len(q) + len(o) - self.closing] = True
            if q is before:
                sizes[-1] += 1
            else:
                sizes.append(1)
            before = q
        end = torch.tensor([len(q) + len(o) for q, o in rows], device=device)
        if self.memory:
            m = self.memory
            m.gate, m.option, m.count = self.gate, option, torch.tensor(sizes, device=device)
            m.group = torch.repeat_interleave(torch.arange(len(sizes), device=device), m.count)
            m.close = end[:, None] + torch.arange(-self.closing, 0, device=device)[None]
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        last = F.layer_norm(hidden[torch.arange(len(rows), device=device), end - 1].float(), hidden.shape[-1:])
        z = last @ self.last
        return z + self.late(last, sizes) if self.late else z


def check(device):
    """The fast kernel must pass gradients through its final memory. Compared with the plain loop."""
    torch.manual_seed(0)
    fast, slow = modeling.torch_chunk_gated_delta_rule, modeling.torch_recurrent_gated_delta_rule
    slow = getattr(slow, "__wrapped__", slow)
    grads, states = [], []
    k, v = torch.randn(3, 90, 4, 32, device=device), torch.randn(3, 90, 4, 32, device=device)
    g, b = -torch.rand(3, 90, 4, device=device) / 9, torch.rand(3, 90, 4, device=device)
    target = torch.randn(3, 4, 32, 32, device=device)
    for f in (fast, slow):
        leaves = [x.clone().requires_grad_() for x in (k, v, g, b)]
        _, state = f(leaves[0], leaves[0], leaves[1], g=leaves[2], beta=leaves[3], initial_state=None,
                     output_final_state=True, use_qk_l2norm_in_kernel=True)
        (state.float() * target).sum().backward()
        states.append(state.detach().float()), grads.append([x.grad for x in leaves])
    error = lambda a, c: ((a - c).norm() / c.norm()).item()
    print("memory error", error(*states), "gradient errors (k, v, g, beta)", [round(error(a, c), 5) for a, c in zip(*grads)])


def report(folder):
    runs = {f.stem: json.loads(f.read_text()) for f in sorted(folder.glob("*_s*.json"))}
    first = next(iter(runs.values()))
    groups = [np.flatnonzero(np.array(first["task"]) == t) for t in TASKS]
    rng = np.random.default_rng(0)
    draws = [g[rng.integers(0, len(g), (4000, len(g)))] for g in groups]
    arms = {}
    for name, d in runs.items():
        assert d["id"] == first["id"]
        right = np.array([np.mean([int(np.argmax(o)) == a for o in v]) for v, a in zip(d["logits"], d["answer"])])
        arm, seed = name.rsplit("_s", 1)
        arms.setdefault(arm, {})[seed] = right
        print(f"{name:12s} {np.mean([right[g].mean() for g in groups]):.3f} | "
              + " ".join(f"{t} {right[g].mean():.3f}" for t, g in zip(TASKS, groups)) + f" | {d['training']['seconds']:.0f}s")
        if arm == "joint":
            moved = np.array([np.argmax(v[0]) != np.argmax(v[1]) for v in d["logits"]])
            print(f"  answers changed by option order: {np.mean([moved[g].mean() for g in groups]):.3f}")
    for a, b in (("rival", "alone"), ("rival", "late"), ("rival", "joint"), ("late", "alone"), ("joint", "alone")):
        seeds = sorted(set(arms.get(a, {})) & set(arms.get(b, {})))
        if seeds:
            v = np.mean([arms[a][s] - arms[b][s] for s in seeds], 0)
            low, high = np.percentile(np.mean([v[d].mean(1) for d in draws], 0), [2.5, 97.5])
            print(f"{a} minus {b}: {np.mean([v[g].mean() for g in groups]):+.3f} ({low:+.3f} to {high:+.3f}), "
                  f"kmmlu {v[groups[0]].mean():+.3f}, seeds {seeds}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["check", "run", "report"])
    p.add_argument("--arm", choices=list(CONFIG["arms"]), default="rival")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default=CONFIG["model"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=ROOT / "runs/rival_memory")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.command == "check":
        return check(a.device)
    if a.command == "report":
        return report(a.out)
    result_file = a.out / f"{a.arm}_s{a.seed}.json"
    if result_file.exists():
        return print(f"{result_file} exists, skipped")
    torch.manual_seed(a.seed)
    base.CONFIG, base.encode = CONFIG, encode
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
        scorer = Scorer(model, a.arm).to(a.device)
        scorer.closing = len(tokenizer.encode("\nAnswer:", add_special_tokens=False))
        print(f"{sum(v.numel() for v in scorer.parameters()):,} new parameters", flush=True)
        training = base.train(scorer, model, tokenizer, data, a.seed, a.device, lora, a.max_steps)
        z = base.score(scorer, model, tokenizer, screen, a.device)
        torch.save(scorer.state_dict(), result_file.with_suffix(".pt"))
        if a.arm == "rival":
            print(f"gate size: mean {CONFIG['gate_scale'] * scorer.gate.abs().mean():.3f}, largest {CONFIG['gate_scale'] * scorer.gate.abs().max():.3f}")
    if a.device == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    result_file.write_text(json.dumps({**{k: [x[k] for x in screen] for k in ("id", "task", "answer")},
                                       "logits": z, "training": training}))
    print(f"wrote {result_file}")


if __name__ == "__main__":
    main()
