"""Does short-answer LoRA training make a hybrid model forget distant evidence?

    python scripts/run_long_recall.py run --arm none
    python scripts/run_long_recall.py run --arm ko --weights runs/lora_baseline/ko_s0.pt
    python scripts/run_long_recall.py report
The rule is in configs/long_recall.json.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from run_lora_baseline import CONFIG as LORA
from run_lora_baseline import ROOT, add_lora, logits

CONFIG = json.loads((ROOT / "configs/long_recall.json").read_text())
FILES = {"en": "eng_Latn", "ko": "kor_Hang"}
PROMPT = {
    "en": "Read the passages, then answer the question by choosing one option.\n\n{}\n\nQuestion: {}\nA. {}\nB. {}\nC. {}\nD. {}\n\nReply with one letter only.",
    "ko": "지문을 읽고 질문에 맞는 답을 하나 고르세요.\n\n{}\n\n질문: {}\nA. {}\nB. {}\nC. {}\nD. {}\n\n기호 하나로만 답하세요.",
}


def load(folder):
    rows = {}
    for language, name in FILES.items():
        if folder:
            path = Path(folder) / f"{name}.jsonl"
        else:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download("facebook/belebele", f"data/{name}.jsonl", repo_type="dataset")
        with open(path, encoding="utf-8") as f:
            rows[language] = {(r["link"], int(r["question_number"])): r for r in map(json.loads, f)}
    return rows


def build(rows):
    keys = sorted(set(rows["en"]) & set(rows["ko"]), key=str)
    rng = random.Random(CONFIG["seed"])
    chosen = rng.sample(keys, CONFIG["questions"])
    items = []
    for key in chosen:
        gold = rows["en"][key]["flores_passage"]
        others, seen = [], {gold}
        for other in rng.sample(keys, len(keys)):
            text = rows["en"][other]["flores_passage"]
            if text not in seen and other[0] != key[0]:
                seen.add(text)
                others.append(other)
            if len(others) == CONFIG["distractors"]:
                break
        items.append((key, others))
    return items


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--arm", default="none")
    p.add_argument("--weights", type=Path)
    p.add_argument("--model", default=LORA["model"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--data", help="folder with the two Belebele files; downloaded when omitted")
    p.add_argument("--out", type=Path, default=ROOT / "runs/long_recall")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.command == "report":
        return report(a.out)
    assert (a.arm == "none") == (a.weights is None), "every arm except none needs --weights"
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()
    if a.weights:
        add_lora(model)
        weights = torch.load(a.weights, map_location=a.device, weights_only=True)
        names = {n for n, v in model.named_parameters() if v.requires_grad}
        assert names == set(weights), "adapter weights do not match the model"
        model.load_state_dict(weights, strict=False)
    letters = [tokenizer.encode(x, add_special_tokens=False)[0] for x in "ABCD"]
    rows = load(a.data)
    items = build(rows)[:a.limit]
    result = {"arm": a.arm, "keys": [str(k) for k, _ in items],
              "answers": [int(rows["en"][k]["correct_answer_num"]) - 1 for k, _ in items]}
    assert result["answers"] == [int(rows["ko"][k]["correct_answer_num"]) - 1 for k, _ in items]
    for language in ("ko", "en"):
        for condition in ("short", "long"):
            texts = []
            for key, others in items:
                r = rows[language][key]
                passages = [r["flores_passage"]]
                if condition == "long":
                    passages += [rows[language][o]["flores_passage"] for o in others]
                prompt = PROMPT[language].format("\n\n".join(passages), r["question"], *[r[f"mc_answer{i}"] for i in range(1, 5)])
                texts.append(tokenizer(tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                    enable_thinking=False), add_special_tokens=False).input_ids)
            order, scores, start = sorted(range(len(texts)), key=lambda j: len(texts[j])), [None] * len(texts), time.time()
            for s in range(0, len(order), CONFIG["batch"]):
                part = order[s:s + CONFIG["batch"]]
                for j, v in zip(part, logits(model, [texts[j] for j in part], letters, a.device).tolist()):
                    scores[j] = v
            result[f"{language}_{condition}"] = scores
            accuracy = np.mean(np.array(scores).argmax(1) == np.array(result["answers"]))
            print(f"{a.arm} {language} {condition}: accuracy {accuracy:.3f}, {np.mean([len(t) for t in texts]):.0f} tokens, "
                  f"{time.time() - start:.0f}s", flush=True)
    (a.out / f"{a.arm}.json").write_text(json.dumps(result))


def report(folder):
    data = {f.stem: json.loads(f.read_text()) for f in sorted(folder.glob("*.json"))}
    base = data["none"]
    n = len(base["answers"])
    draw = np.random.default_rng(0).integers(0, n, (5000, n))
    right = lambda d, name: (np.array(d[name]).argmax(1) == np.array(d["answers"])).astype(float)
    print(f"{n} questions")
    for arm, d in data.items():
        assert d["keys"] == base["keys"]
        for language in ("ko", "en"):
            short, long = right(d, f"{language}_short"), right(d, f"{language}_long")
            extra = (short - long) - (right(base, f"{language}_short") - right(base, f"{language}_long"))
            low, high = np.percentile(extra[draw].mean(1), [2.5, 97.5])
            print(f"{arm:5s} {language} short {short.mean():.3f} long {long.mean():.3f} loss {(short - long).mean():+.3f} "
                  f"| extra loss against none {extra.mean():+.3f} ({low:+.3f} to {high:+.3f})")


if __name__ == "__main__":
    main()
