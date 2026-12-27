"""Untrained models that accept new categories, on short Korean messages (configs/application_pilot.json).

    python research/application/pilot.py embedding|nli|reference --out DIR [--model PATH]
    python research/application/pilot.py report --out DIR
"""
import argparse
import gzip
import json
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "configs/application_pilot.json").read_text(encoding="utf-8"))
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ASK = {"routing": "이 말은 어느 분야의 요청인가?", "topic": "이 뉴스 제목의 주제는 무엇인가?"}


def load(task):
    """Public test texts with the index of the right category."""
    import pandas as pd

    names = list(CONFIG["tasks"][task]["labels"])
    if task == "routing":
        file = hf_hub_download("mteb/amazon_massive_intent", "test/ko.json.gz", repo_type="dataset")
        rows = [json.loads(line) for line in gzip.open(file, "rt", encoding="utf-8")]
        rows = [(r["text"], names.index(r["label"].split("_")[0])) for r in rows]
    else:
        file = hf_hub_download("klue/klue", "ynat/validation-00000-of-00001.parquet", repo_type="dataset")
        rows = [(r.title, int(r.label)) for r in pd.read_parquet(file).itertuples()]
    random.Random(f"application-{task}").shuffle(rows)
    return rows[: CONFIG["tasks"][task]["items"]], list(CONFIG["tasks"][task]["labels"].values())


@torch.inference_mode()
def embedding(rows, labels, name):
    from transformers import AutoModel, AutoTokenizer

    tokenizer, model = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()

    def embed(texts):
        out = []
        for i in range(0, len(texts), 32):
            batch = tokenizer(texts[i:i + 32], padding=True, truncation=True, max_length=128, return_tensors="pt")
            out.append(torch.nn.functional.normalize(model(**batch).last_hidden_state[:, 0].float(), dim=-1))
        return torch.cat(out)

    return (embed([t for t, _ in rows]) @ embed(labels).T).tolist()


@torch.inference_mode()
def nli(rows, labels, name):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval()
    entail = next(i for i, x in model.config.id2label.items() if x.lower().startswith("entail"))
    scores = []
    for text, _ in rows:
        batch = tokenizer([text] * len(labels), [f"이 글의 주제는 {x}이다." for x in labels], padding=True, return_tensors="pt")
        scores.append(model(**batch).logits.float().log_softmax(-1)[:, entail].tolist())
    return scores


@torch.inference_mode()
def reference(rows, labels, name, ask):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).eval()
    letters = [tokenizer.encode(f" {x}", add_special_tokens=False)[-1] for x in LETTERS[: len(labels)]]
    body = "\n".join(f"{LETTERS[k]}. {x}" for k, x in enumerate(labels))
    scores = []
    for text, _ in rows:
        ids = tokenizer(f"{text}\n\n{ask}\n{body}\nAnswer:", add_special_tokens=False, return_tensors="pt").input_ids
        scores.append(model(ids, logits_to_keep=1).logits[0, -1, letters].float().tolist())
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["embedding", "nli", "reference", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model")
    p.add_argument("--tasks", nargs="+", default=list(CONFIG["tasks"]))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.arm != "report":
        name = a.model or CONFIG["rivals"][a.arm]
        for task in a.tasks:
            rows, labels = load(task)
            extra = (ASK[task],) if a.arm == "reference" else ()
            z = {"embedding": embedding, "nli": nli, "reference": reference}[a.arm](rows, labels, name, *extra)
            (a.out / f"{a.arm}_{task}.json").write_text(json.dumps({"answer": [y for _, y in rows], "scores": z}))
        return
    rng, right = np.random.default_rng(0), {}
    for arm in ("embedding", "nli", "reference"):
        for task in CONFIG["tasks"]:
            r = json.loads((a.out / f"{arm}_{task}.json").read_text())
            right[arm, task] = (np.argmax(r["scores"], 1) == np.array(r["answer"])).astype(float)
        print(arm, {t: round(100 * right[arm, t].mean(), 1) for t in CONFIG["tasks"]})
    for arm in ("embedding", "nli"):
        gaps = [right[arm, t] - right["reference", t] for t in CONFIG["tasks"]]
        boot = [np.mean([g[rng.integers(len(g), size=len(g))].mean() for g in gaps]) for _ in range(4000)]
        low, high = np.percentile(boot, [2.5, 97.5])
        print(f"{arm} minus reference {100 * np.mean([g.mean() for g in gaps]):+.1f} ({100 * low:.1f} to {100 * high:.1f})")


if __name__ == "__main__":
    main()
