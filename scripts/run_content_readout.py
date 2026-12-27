"""Can a model be cut far below half depth if options are read by content instead of by letter?

    python scripts/run_content_readout.py run
    python scripts/run_content_readout.py report
Configurations and the rule are in configs/content_readout.json. `run` skips what is finished.
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

import run_korean_student as student
import run_size_and_cut as cuts
import run_two_way as study

CONFIG = json.loads((cuts.ROOT / "configs/content_readout.json").read_text())


class Row(list):
    """Token numbers of a prompt, with the position of each option's last token."""


def encode(tokenizer, text, ask, options):
    row = Row(tokenizer.encode(f"{text}\n\n", add_special_tokens=False))
    before, prompt, last = len(row), f"{ask}\n", []
    for k, option in enumerate(options):
        prompt += f"{'ABCDEFG'[k]}. {option}"
        last.append(len(prompt) - 1)
        prompt += "\n"
    part = tokenizer(prompt + "Answer:", add_special_tokens=False, return_offsets_mapping=True)
    row += part["input_ids"]
    spans = part["offset_mapping"]
    row.ends = [before + max(i for i, (a, b) in enumerate(spans) if a <= c < b) for c in last]
    return row


def logits(model, head, rows, device):
    """Same single pass as the letter readout. Missing options get a very low score."""
    length = torch.tensor([len(r) for r in rows], device=device)
    ids = torch.zeros(len(rows), int(length.max()), dtype=torch.long, device=device)
    ends = torch.zeros(len(rows), 4, dtype=torch.long, device=device)
    missing = torch.ones(len(rows), 4, dtype=torch.bool, device=device)
    for j, r in enumerate(rows):
        ids[j, :len(r)] = torch.tensor(list(r), device=device)
        ends[j, :len(r.ends)] = torch.tensor(r.ends, device=device)
        missing[j, :len(r.ends)] = False
    mask = (torch.arange(ids.shape[1], device=device)[None] < length[:, None]).long()
    hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    states = hidden[torch.arange(len(rows), device=device)[:, None], ends].float()
    return (states @ head).masked_fill(missing, -1e4)


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    letters = student.encode
    for size, layers in CONFIG["stage_1"]:
        file = a.out / f"{size}_{layers}_s{a.seed}.json"
        if file.exists():
            continue
        torch.manual_seed(a.seed)
        student.encode = letters  # The data filter must stay the one of the letter runs.
        model, tokenizer, _ = cuts.load_cut(size, layers, a.device)
        data, screen = study.load_data(tokenizer)
        for x in screen[:200]:  # The prompt itself must not change.
            assert list(encode(tokenizer, x["text"], x["ask"], x["options"])) == letters(tokenizer, x["text"], x["ask"], x["options"])
        if a.limit:
            data, screen = (v[::max(1, len(v) // a.limit)] for v in (data, screen))
        params, _ = student.base.add_lora(model)
        study.prepare(model, "attention")
        student.encode, student.logits = encode, logits
        head = torch.nn.Parameter(torch.zeros(model.config.get_text_config().hidden_size, device=a.device))
        print(f"content {size}/{layers}: {len(data)} training, {len(screen)} screen questions", flush=True)
        training = student.train(model, head, tokenizer, data, "label", a.seed, {}, a.device, [*params, head], a.max_steps)
        z = student.score(model, head, tokenizer, screen, a.device, 16)
        file.write_text(json.dumps({**{k: [x[k] for x in screen] for k in ("id", "task", "answer")},
                                    "logits": z, "training": training}))
        print(f"wrote {file}", flush=True)
        del model, head, params
        gc.collect()
        torch.cuda.empty_cache()


def report(a):
    known = cuts.CONFIG["already_trained"]
    files = {f"letter {s}/{n}": cuts.ROOT / known[f"{s}/{n}"] if f"{s}/{n}" in known else cuts.RESULTS / f"{s}_{n}_s0.json"
             for s, n in cuts.PAIRS}
    files |= {f"content {s}/{n}": a.out / f"{s}_{n}_s{a.seed}.json" for s, n in CONFIG["stage_1"]}
    times = json.loads((cuts.ROOT / "runs/size_and_cut/latency.json").read_text())
    right, first = {}, None
    for name, file in files.items():
        d = json.loads(file.read_text())
        first = first or d
        assert d["id"] == first["id"]
        right[name] = np.array([np.mean([int(np.argmax(o)) == y for o in v]) for v, y in zip(d["logits"], d["answer"])])
        groups = [np.flatnonzero(np.array(d["task"]) == t) for t in study.TASKS]
        by = [100 * right[name][g].mean() for g in groups]
        print(f"{name:16s} {times[name.split()[1]][0]['median_ms']:5.1f} ms | {np.mean(by):.1f} | "
              + " ".join(f"{t} {v:.1f}" for t, v in zip(study.TASKS, by))
              + f" | last loss {np.mean(d['training']['losses'][-100:]):.3f} | {d['training']['seconds']:.0f} s")
    rng = np.random.default_rng(0)
    draws = [g[rng.integers(0, len(g), (10000, len(g)))] for g in groups]
    for x, y in (("content 4B/12", "letter 4B/12"), ("content 4B/12", "letter 2B/12"), ("content 4B/12", "content 2B/12"),
                 ("content 4B/12", "content 0.8B/24"), ("content 4B/12", "letter 2B/16"), ("content 4B/8", "letter 4B/8"),
                 ("content 4B/8", "letter 2B/12"), ("content 2B/12", "letter 2B/12"), ("content 0.8B/24", "letter 0.8B/24")):
        gap = 100 * (right[x] - right[y])
        low, high = np.percentile(np.mean([gap[d].mean(1) for d in draws], 0), [2.5, 97.5])
        print(f"{x} minus {y}: {np.mean([gap[g].mean() for g in groups]):+.1f} ({low:+.1f} to {high:+.1f})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=cuts.ROOT / "runs/content_readout")
    a = p.parse_args()
    {"run": run, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
