"""Does the content onset of the frozen model predict which new cuts can learn to answer by letter?

    python scripts/run_onset_cuts.py run
    python scripts/run_onset_cuts.py report
Cuts, predictions and the rule are in configs/onset_cuts.json. `run` skips what is finished.
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

import run_confirm_content as confirm
import run_half_depth as half
import run_korean_student as student
import run_two_way as study

CONFIG = json.loads((half.ROOT / "configs/onset_cuts.json").read_text())


def run(a):
    for cut in CONFIG["cuts"]:
        file = a.out / f"{cut['size']}_{cut['layers']}_s{a.seed}.json"
        if file.exists():
            continue
        torch.manual_seed(a.seed)
        student.encode, student.logits = confirm.PLAIN
        model, tokenizer, head = confirm.load(cut, a, a.device)
        data, screen = study.load_data(tokenizer)
        if a.limit:
            data, screen = (v[::max(1, len(v) // a.limit)] for v in (data, screen))
        params, _ = student.base.add_lora(model)
        if cut["family"] == "qwen3.5":
            study.prepare(model, "attention")
        else:
            model.gradient_checkpointing_enable({"use_reentrant": False})
        print(f"{file.stem}: {len(data)} training, {len(screen)} screen questions", flush=True)
        training = student.train(model, head, tokenizer, data, "label", a.seed, {}, a.device, params, a.max_steps)
        torch.cuda.empty_cache()
        z = student.score(model, head, tokenizer, screen, a.device, 16)
        file.write_text(json.dumps({**{k: [x[k] for x in screen] for k in ("id", "task", "answer")},
                                    "logits": z, "training": training}))
        print(f"wrote {file}", flush=True)
        del model, head, params
        gc.collect()
        torch.cuda.empty_cache()


def report(a):
    right, against = 0, 0
    for cut in CONFIG["cuts"]:
        d = json.loads((a.out / f"{cut['size']}_{cut['layers']}_s{a.seed}.json").read_text())
        ok = np.array([np.mean([int(np.argmax(o)) == y for o in v]) for v, y in zip(d["logits"], d["answer"])])
        task = np.array(d["task"])
        by = [100 * ok[task == t].mean() for t in study.TASKS]
        learned = np.mean(by) >= 55
        hit = learned == cut["learns"]
        right += hit
        against += hit and (cut["size"], cut["layers"]) in (("0.8B", 10), ("2B", 10), ("4B", 14))
        print(f"{cut['size']}/{cut['layers']}: {np.mean(by):.1f} | " + " ".join(f"{t} {v:.1f}" for t, v in zip(study.TASKS, by))
              + f" | last loss {np.mean(d['training']['losses'][-100:]):.3f} | {d['training']['seconds']:.0f} s | predicted "
              + f"{'learns' if cut['learns'] else 'fails'}: {'right' if hit else 'WRONG'}")
    print(f"{right} of {len(CONFIG['cuts'])} right, {against} of 3 against the half rule:",
          "PASSED" if right >= 7 and against >= 2 else "FAILED")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=half.ROOT / "runs/onset_cuts")
    p.add_argument("--models", type=Path, default=half.ROOT / "runs/cut_models")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"run": run, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
