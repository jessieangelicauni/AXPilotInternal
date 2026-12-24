"""Ask backbones the test questions without training, with and without worked examples."""

import argparse
import json
from pathlib import Path
import torch
from korean_decision.composition import balanced, make_items
from run_composition_test import load_backbone, load_events

INSTRUCTION = "글에서 질문한 사람에 대한 부정만 셉니다. 두 부정은 서로 취소됩니다. 대화의 '아니'는 질문의 내용을 부정합니다.\n\n"


# Empat contoh dari kata kerja training: dua jawaban "예" dan dua "아니요", dari kalimat dan percakapan.
def worked_examples(events):
    amounts = dict(composed=None, matched=None, talk_composed=None, talk_matched=None)
    items = make_items(events[:1], "train", amounts, "worked")
    chosen = [next(i for i in items if i["group"] == group) for group in amounts]
    return INSTRUCTION + "".join(f"{i['text']}\n답: {'예' if i['label'] else '아니요'}\n\n" for i in chosen)


# Jawaban diambil dari logit "예" dan "아니요" pada satu kali pembacaan.
@torch.no_grad()
def ask_yes_no(model, tokenizer, texts, batch_size=16):
    yes, no = (tokenizer.encode(word, add_special_tokens=False)[0] for word in (" 예", " 아니요"))
    rows = [tokenizer.encode(text + "\n답:", add_special_tokens=False) for text in texts]
    order, scores = sorted(range(len(rows)), key=lambda n: len(rows[n])), [0.0] * len(rows)
    device = next(model.parameters()).device
    for begin in range(0, len(order), batch_size):
        batch = order[begin:begin + batch_size]
        width = max(len(rows[n]) for n in batch)
        ids = torch.zeros(len(batch), width, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for k, n in enumerate(batch):
            ids[k, :len(rows[n])], mask[k, :len(rows[n])] = torch.tensor(rows[n]), 1
        hidden = model.model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(batch), device=device), mask.sum(1).to(device) - 1]
        logits = model.lm_head(last).float()
        for n, value in zip(batch, (logits[:, yes] - logits[:, no]).tolist()):
            scores[n] = value
    return scores


# Melaporkan balanced accuracy pada ambang nol dan pada ambang terbaik dari kata kerja validation.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--models", help="local folder with the model folders")
    parser.add_argument("--verbs", type=int, default=100, help="number of test verbs")
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    config = json.loads(Path(arguments.config).read_text(encoding="utf-8"))
    folder, events = Path(arguments.run_dir), load_events(config)
    folder.mkdir(parents=True, exist_ok=True)
    amounts = dict(composed=8, matched=8, talk_composed=None, talk_matched=None, one=4, talk_one=3)
    items = {split: make_items(events[split][:count], split, amounts, "prompt-" + split)
             for split, count in (("validation", 20), ("test", arguments.verbs))}
    for name, source in config["prompt_models"].items():
        output = folder / (name + "_prompt.json")
        if output.exists():
            continue
        tokenizer, model = load_backbone(source, config, arguments)
        report = {}
        for style, prefix in (("plain", ""), ("examples", worked_examples(events["train"]))):
            scores = {split: ask_yes_no(model, tokenizer, [prefix + i["text"] for i in rows]) for split, rows in items.items()}

            # Ambang dipilih agar kecenderungan menjawab "ya" tidak merugikan model.
            def accuracy(split, threshold):
                right = [(s > threshold) == bool(i["label"]) for s, i in zip(scores[split], items[split])]
                return {kind: sum(v) / len(v) for kind, v in (
                    ("sentences", balanced(items[split], right, "composed", "matched")),
                    ("dialogues", balanced(items[split], right, "talk_composed", "talk_matched")))} | {
                    "one": sum(r for r, i in zip(right, items[split]) if i["group"] in ("one", "talk_one"))
                    / sum(i["group"] in ("one", "talk_one") for i in items[split])}

            best = max(sorted(scores["validation"]), key=lambda t: sum(accuracy("validation", t).values()))
            report[style] = dict(threshold=best, at_zero=accuracy("test", 0.0), tuned=accuracy("test", best), scores=scores["test"])
        output.write_text(json.dumps(report) + "\n", encoding="utf-8")
        print(name, {s: {k: r[k] for k in ("at_zero", "tuned")} for s, r in report.items()}, flush=True)
        del model


if __name__ == "__main__":
    main()
