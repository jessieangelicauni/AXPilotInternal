"""Does a hybrid decision model gain when its Gated DeltaNet layers also read right to left?

    python scripts/run_two_way.py run --arm two_way --seed 0
    python scripts/run_two_way.py report
Arms, data and the rule are in configs/two_way.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import transformers.models.qwen3_5.modeling_qwen3_5 as modeling

import run_korean_student as student

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/two_way.json").read_text())
TASKS = student.TASKS


def load_data(tokenizer):
    first, size = CONFIG["kmmlu_screen_start"], CONFIG["screen"]
    student.CONFIG = {**student.CONFIG, "lr": CONFIG["lr"], "batch": CONFIG["batch"], "epochs": CONFIG["epochs"],
                      "train": {**CONFIG["train"], "kmmlu": first + size["kmmlu"]}, "dev": size}
    rows = student.load_split("train", tokenizer)
    number = lambda x: int(x["id"].rsplit("-", 1)[1])
    train = [x for x in rows if x["task"] != "kmmlu" or number(x) < CONFIG["train"]["kmmlu"]]
    screen = [x for x in rows if x["task"] == "kmmlu" and number(x) >= first]
    screen += [x for x in student.load_split("dev", tokenizer) if x["task"] != "kmmlu"]
    text = lambda x: "|".join([x["text"], x["ask"], *x["options"]])
    seen = {text(x) for x in screen}
    train = [x for x in train if text(x) not in seen]
    print({t: (sum(x["task"] == t for x in train), sum(x["task"] == t for x in screen)) for t in TASKS}, flush=True)
    return train, screen


class Split:
    """Every second head of each Gated DeltaNet layer reads right to left. Each layer still runs once."""

    def __init__(self, model):
        heads = next(m for m in model.modules() if isinstance(m, modeling.Qwen3_5GatedDeltaNet))
        assert heads.num_v_heads == heads.num_k_heads
        self.kernel, self.mask = modeling.torch_chunk_gated_delta_rule, None
        modeling.torch_chunk_gated_delta_rule = self.run

    @staticmethod
    def turn(x):
        return torch.stack([x[:, :, 0::2], x[:, :, 1::2].flip(1)], 3).flatten(2, 3)

    def run(self, query, key, value, g, beta, **kwargs):
        # Nothing is written at the padding, which comes first for the reversed heads.
        real = self.mask[..., None].to(beta.dtype)
        out, state = self.kernel(*(self.turn(x) for x in (query, key, value)), g=self.turn(g * real),
                                 beta=self.turn(beta * real), **kwargs)
        return self.turn(out), state


class Reverse(torch.nn.Module):
    """Adds a right-to-left pass of the same kernel to every Gated DeltaNet layer."""

    def __init__(self, model):
        super().__init__()
        modules = [m for m in model.modules() if isinstance(m, modeling.Qwen3_5GatedDeltaNet)]
        self.gate = torch.nn.Parameter(torch.zeros(len(modules), modules[0].num_v_heads))
        self.kernel, self.layer, self.mask = modeling.torch_chunk_gated_delta_rule, None, None
        modeling.torch_chunk_gated_delta_rule = self.run
        for number, module in enumerate(modules):
            # The hook also fires when checkpointing repeats a layer.
            module.register_forward_pre_hook(lambda m, inputs, number=number: setattr(self, "layer", number))

    def run(self, query, key, value, g, beta, **kwargs):
        out, state = self.kernel(query, key, value, g=g, beta=beta, **kwargs)
        # Reversed, the padding comes first. Nothing is written there, so the memory is still empty at the last word.
        real = self.mask[..., None].to(beta.dtype)
        back, _ = self.kernel(query.flip(1), key.flip(1), value.flip(1), g=(g * real).flip(1), beta=(beta * real).flip(1),
                              initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True)
        gate = (CONFIG["gate_scale"] * self.gate[self.layer]).to(out.dtype)
        return out + back.flip(1) * gate[None, None, :, None], state


def prepare(model, arm):
    """Switches the reading direction and replaces the study's forward pass, which has no padding mask."""
    reverse = Reverse(model) if arm == "two_way" else Split(model) if arm == "split" else None
    if arm != "causal":
        model.config.get_text_config().is_causal = False
    model.gradient_checkpointing_enable({"use_reentrant": False})

    def logits(model, head, rows, device):
        length = torch.tensor([len(r) for r in rows], device=device)
        ids = torch.zeros(len(rows), int(length.max()), dtype=torch.long, device=device)
        for j, r in enumerate(rows):
            ids[j, :len(r)] = torch.tensor(r, device=device)
        mask = (torch.arange(ids.shape[1], device=device)[None] < length[:, None]).long()
        if reverse is not None:
            reverse.mask = mask
        hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        return hidden[torch.arange(len(rows), device=device), length - 1].float() @ head.T

    student.logits = logits
    return reverse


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
        print(f"{name:14s} {np.mean([right[g].mean() for g in groups]):.3f} | "
              + " ".join(f"{t} {right[g].mean():.3f}" for t, g in zip(TASKS, groups))
              + f" | {d['training']['seconds']:.0f}s, last losses {np.mean(d['training']['losses'][-100:]):.3f}")
    for a, b in (("two_way", "causal"), ("two_way", "attention"), ("split", "causal"), ("split", "attention"), ("attention", "causal")):
        seeds = sorted(set(arms.get(a, {})) & set(arms.get(b, {})))
        if seeds:
            v = np.mean([arms[a][s] - arms[b][s] for s in seeds], 0)
            low, high = np.percentile(np.mean([v[d].mean(1) for d in draws], 0), [2.5, 97.5])
            print(f"{a} minus {b}: {np.mean([v[g].mean() for g in groups]):+.3f} ({low:+.3f} to {high:+.3f}), seeds {seeds} | "
                  + " ".join(f"{t} {v[g].mean():+.3f}" for t, g in zip(TASKS, groups)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--arm", choices=list(CONFIG["arms"]), default="two_way")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default=CONFIG["model"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=ROOT / "runs/two_way")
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
    params, _ = student.base.add_lora(model)
    reverse = prepare(model, a.arm)
    if a.arm == "two_way":
        reverse.to(a.device)
        params = [*params, reverse.gate]
    print(f"{a.arm}: {len(data)} training, {len(screen)} screen questions", flush=True)
    training = student.train(model, head, tokenizer, data, "label", a.seed, {}, a.device, params, a.max_steps)
    z = student.score(model, head, tokenizer, screen, a.device, 16)
    if a.arm == "two_way":
        gate = CONFIG["gate_scale"] * reverse.gate.detach().abs()
        print(f"gate size: mean {gate.mean():.3f}, largest {gate.max():.3f}")
    if a.device == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    result_file.write_text(json.dumps({**{k: [x[k] for x in screen] for k in ("id", "task", "answer")},
                                       "logits": z, "training": training}))
    print(f"wrote {result_file}")


if __name__ == "__main__":
    main()
