"""Fine-tune a whole Korean encoder on the same texts as the heads, as a strong ordinary baseline."""

import argparse
import json
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn
from korean_decision.composition import make_items, training_rows
from run_composition_test import load_backbone, load_events


class EncoderClassifier(nn.Module):
    """Encoder with one linear layer on the first token."""

    # Lapisan keputusan mulai dari nol agar loss awal sama untuk setiap seed.
    def __init__(self, encoder):
        super().__init__()
        self.encoder, self.decide = encoder, nn.Linear(encoder.config.hidden_size, 1)
        nn.init.zeros_(self.decide.weight)

    # Token pertama adalah CLS pada kedua encoder Korea.
    def forward(self, ids, mask):
        return self.decide(self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0].float()).squeeze(-1)


# Mengubah teks menjadi batch berisi padding di kanan.
def make_batch(tokenizer, rows, device):
    width = max(map(len, rows))
    ids = torch.full((len(rows), width), tokenizer.pad_token_id)
    mask = torch.zeros_like(ids)
    for n, row in enumerate(rows):
        ids[n, :len(row)], mask[n, :len(row)] = torch.tensor(row), 1
    return ids.to(device), mask.to(device)


# Menghitung logit tanpa gradien; urutan hasil sama dengan urutan teks.
@torch.no_grad()
def predict(model, tokenizer, rows, device):
    order, scores = sorted(range(len(rows)), key=lambda n: len(rows[n])), [0.0] * len(rows)
    model.eval()
    for begin in range(0, len(order), 128):
        batch = order[begin:begin + 128]
        with torch.autocast(torch.device(device).type, torch.bfloat16):
            values = model(*make_batch(tokenizer, [rows[n] for n in batch], device))
        for n, value in zip(batch, values.tolist()):
            scores[n] = round(value, 3)
    return scores


# Melatih seluruh encoder; epoch terbaik dipilih dari validation yang disaring seperti training.
def train(source, config, arguments, texts, labels, rule, rate, seed):
    torch.manual_seed(seed)
    tokenizer, encoder = load_backbone(source, dict(config, dtype="float32"), arguments)
    model = EncoderClassifier(encoder).to(arguments.device)
    # Token khusus dan kata biasa dilatih bersama dengan learning rate yang sama.
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    rows = {split: training_rows(arguments.items[split], *rule) for split in ("train", "validation")}
    size = config["finetune"]["batch_size"]
    total = config["finetune"]["epochs"] * -(-len(rows["train"]) // size)
    # Pemanasan 10% lalu turun linear ke nol.
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1) / (0.1 * total), max(0.0, (total - s) / (0.9 * total))))
    best, saved = float("inf"), None
    target = torch.tensor([labels["validation"][n] for n in rows["validation"]])
    for _ in range(config["finetune"]["epochs"]):
        model.train()
        for order in torch.randperm(len(rows["train"])).split(size):
            batch = [rows["train"][k] for k in order]
            with torch.autocast(torch.device(arguments.device).type, torch.bfloat16):
                logit = model(*make_batch(tokenizer, [texts["train"][n] for n in batch], arguments.device))
            loss = F.binary_cross_entropy_with_logits(logit, torch.tensor([labels["train"][n] for n in batch], device=logit.device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
        scores = torch.tensor(predict(model, tokenizer, [texts["validation"][n] for n in rows["validation"]], arguments.device))
        value = float(F.binary_cross_entropy_with_logits(scores, target))
        if value < best:
            best, saved = value, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(saved)
    return model, tokenizer, best


# Setiap run ditulis langsung agar dapat dilanjutkan; formatnya sama dengan hasil head.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--models", help="local folder with the model folders")
    arguments = parser.parse_args()
    config = json.loads(Path(arguments.config).read_text(encoding="utf-8"))
    folder, settings = Path(arguments.run_dir), config["finetune"]
    folder.mkdir(parents=True, exist_ok=True)
    arguments.items = {split: make_items(events, config.get("names", {}).get(split, split), config["amounts"][split], f"{config['data_seed']}-{split}")
                       for split, events in load_events(config).items()}
    labels = {split: [float(i["label"]) for i in rows] for split, rows in arguments.items.items()}
    for name in settings["models"]:
        source, log = config["models"][name], folder / f"finetuned_{name}_runs.jsonl"
        saved = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
        tokenizer = load_backbone(source, config, arguments)[0]
        texts = {split: [tokenizer.encode(i["text"]) for i in rows] for split, rows in arguments.items.items()}
        rate = next((row["rate"] for row in saved if "rate" in row), None)
        with log.open("a", encoding="utf-8") as stream:
            if rate is None:
                losses = [train(source, config, arguments, texts, labels, ("A",), r, 100)[2] for r in settings["rates"]]
                rate = settings["rates"][losses.index(min(losses))]
                stream.write(json.dumps(dict(rate=rate, losses=losses)) + "\n")
                stream.flush()
            done = {(row["key"], row["seed"]) for row in saved if "key" in row}
            for test, fold in (("A", 0), ("B", 0), ("C_talk", 0), ("C_text", 0)):
                for seed in settings["seeds"]:
                    key = f"{test}/finetuned/{fold}"
                    if (key, seed) in done:
                        continue
                    begin = time.perf_counter()
                    model, tokenizer, _ = train(source, config, arguments, texts, labels, (test, fold), rate, seed)
                    row = dict(key=key, seed=seed, test=predict(model, tokenizer, texts["test"], arguments.device),
                               seconds=round(time.perf_counter() - begin, 1))
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    print(name, key, seed, row["seconds"], flush=True)
                    del model


if __name__ == "__main__":
    main()
