"""Training and evaluation of word-budget memory against its nearest controls."""

import hashlib
import json
from pathlib import Path
import random
import time
import torch
from torch.nn import functional as F
from .files import replace_file
from .lora import add_lora
from .prompts import get_label_ids
from .split_test import encode_item, fit_temperature, make_item
from .word_memory import install_word_memory, word_layout_for
from .words import byte_vocabulary, resplit, token_bytes, word_layout

LORA_LAYERS = ("in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj")


# Menentukan sumber teks agar contoh dari sumber sama tidak masuk dua bagian data.
def group_of(task, row):
    text = {"ynat": "title", "boolq": "paragraph", "wic": "word", "copa": "premise"}[task]
    return hashlib.sha256(row[text].strip().encode()).hexdigest()


# Membagi train resmi menjadi train, selection, dan calibration per kelompok sumber.
def split_rows(task, rows, tokenizers, config):
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(group_of(task, row), []).append(index)
    order = sorted(groups)
    random.Random(f"{config['split_seed']}-{task}").shuffle(order)
    parts, position = {}, 0
    for part in ("selection", "calibration", "train"):
        parts[part] = []
        while len(parts[part]) < config[part + "_items"]:
            if position == len(order):
                raise ValueError(f"not enough {task} rows for {part}")
            for index in groups[order[position]]:
                item = make_item(task, rows[index])
                if len(set(item[2])) == len(item[2]) and all(
                        encode_item(t, item, config["max_tokens"]) for t in tokenizers):
                    parts[part].append((task, index, item))
            position += 1
        parts[part] = parts[part][: config[part + "_items"]]
    return parts


# Mengacak batas kata tetapi mempertahankan ukuran kata; dipakai hanya pada ablasi.
def scramble_words(word_ids, units, seed):
    blocks = {}
    for word, size in zip(word_ids, units):
        blocks.setdefault(word, []).append(size)
    order = list(blocks.values())
    random.Random(seed).shuffle(order)
    return ([n for n, block in enumerate(order) for _ in block], [size for block in order for size in block])


class StudyModel(torch.nn.Module):
    # Menyiapkan satu arm: bobot dasar beku, LoRA, dan memori kata bila diminta.
    def __init__(self, model, tokenizer, arm, config):
        super().__init__()
        self.tokenizer, self.arm, self.config = tokenizer, arm, config
        self.labels = get_label_ids(tokenizer)
        self.vocabulary = byte_vocabulary(tokenizer)
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        model.requires_grad_(False)
        self.context = None
        if arm["memory"] is not None:
            self.context = install_word_memory(model, arm["memory"], config["word_exponent"])
        if arm["memory"] == "token":
            for module in model.modules():
                if hasattr(module, "word_scale"):
                    module.word_scale.requires_grad_(False)
        add_lora(model, config["lora_rank"], config["lora_alpha"], LORA_LAYERS)
        self.model = model

    # Mengumpulkan parameter yang dilatih; hanya bagian ini yang masuk checkpoint.
    def trained(self):
        return {name: p for name, p in self.named_parameters() if p.requires_grad}

    # Membentuk batch dengan padding kanan; re-split opsional tidak mengubah teks.
    def batch(self, items, *, limit, split_seed=None):
        rows = []
        for number, (_, index, item) in enumerate(items):
            encoded = encode_item(self.tokenizer, item, limit)
            if encoded is None:
                raise ValueError("item exceeds the token limit; nothing was truncated")
            ids, allowed = encoded
            pieces = token_bytes(self.tokenizer, ids)
            if split_seed is not None:
                ids, _ = resplit(ids, pieces, allowed, self.vocabulary, rate=self.config["resplit_rate"],
                                 seed=f"{split_seed}-{index}-{number}")
                pieces = token_bytes(self.tokenizer, ids)
            words, units = word_layout(pieces)
            if self.arm.get("scramble"):
                words, units = scramble_words(words, units, f"scramble-{index}")
            rows.append((ids, words, units))
        width, device = max(len(r[0]) for r in rows), next(self.parameters()).device
        ids = torch.full((len(rows), width), self.pad, device=device)
        words, units = torch.zeros_like(ids), torch.ones_like(ids)
        mask = torch.zeros_like(ids)
        for n, (row_ids, row_words, row_units) in enumerate(rows):
            size = len(row_ids)
            ids[n, :size] = torch.tensor(row_ids, device=device)
            words[n, :size] = torch.tensor(row_words, device=device)
            words[n, size:] = row_words[-1] + 1
            units[n, :size] = torch.tensor(row_units, device=device)
            mask[n, :size] = 1
        return ids, mask, words, units

    # Membaca seluruh prompt sekali lalu menilai huruf pilihan; opsi kosong ditutup.
    def forward(self, items, *, limit, split_seed=None):
        ids, mask, words, units = self.batch(items, limit=limit, split_seed=split_seed)
        arguments = dict(input_ids=ids, attention_mask=mask, use_cache=False)
        if self.context is None:
            hidden = self.model.model(**arguments).last_hidden_state
        else:
            with word_layout_for(self.context, words, units):
                hidden = self.model.model(**arguments).last_hidden_state
        last = hidden[torch.arange(len(items), device=ids.device), mask.sum(1) - 1].float()
        counts = [len(item[2][2]) for item in items]
        letters = self.model.get_input_embeddings().weight[self.labels[: max(counts)]].float()
        scores = last @ letters.T
        for n, count in enumerate(counts):
            scores[n, count:] = float("-inf")
        if not torch.isfinite(scores[:, :2]).all():
            raise FloatingPointError("non-finite answer scores")
        return scores


# Menyimpan file secara atomik agar mati listrik tidak merusak hasil sebelumnya.
def save_atomic(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".json":
        temporary.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
    else:
        torch.save(value, temporary)
    replace_file(temporary, path)


# Menghasilkan logit per contoh; urutan panjang hanya mempercepat padding.
@torch.no_grad()
def predict(model, items, *, limit, batch_size, split_seed=None):
    model.eval()
    order = sorted(range(len(items)), key=lambda n: len(items[n][2][0]))
    output = [None] * len(items)
    for start in range(0, len(order), batch_size):
        for n in order[start : start + batch_size]:
            # Satu contoh per forward pada re-split menjaga seed per contoh tetap sama.
            if split_seed is not None:
                scores = model([items[n]], limit=limit, split_seed=split_seed)[0]
                output[n] = scores[: len(items[n][2][2])].tolist()
        if split_seed is None:
            chosen = order[start : start + batch_size]
            for n, scores in zip(chosen, model([items[n] for n in chosen], limit=limit)):
                output[n] = scores[: len(items[n][2][2])].tolist()
    return output


# Rata-rata log loss yang memberi bobot sama pada setiap task.
def task_loss(items, logits, temperatures=None):
    losses = {}
    for (task, _, item), row in zip(items, logits):
        t = 1.0 if temperatures is None else temperatures[task]
        losses.setdefault(task, []).append(float(F.cross_entropy(torch.tensor([row]) / t, torch.tensor([item[3]]))))
    return sum(sum(v) / len(v) for v in losses.values()) / len(losses)


# Melatih satu run; checkpoint memuat optimizer, posisi, dan waktu agar dapat dilanjutkan.
def train_run(model, items, *, seed, learning_rate, folder, config, fraction=1.0, max_steps=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(arm=model.arm, seed=seed, learning_rate=learning_rate, fraction=fraction,
                    config=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest())
    used = list(items)
    random.Random(seed).shuffle(used)
    used = used[: int(len(used) * fraction)]
    torch.manual_seed(seed)
    for name, parameter in model.trained().items():
        if name.endswith("adapter_down"):
            torch.nn.init.kaiming_uniform_(parameter, a=5**0.5)
    trained = model.trained()
    scale = [p for n, p in trained.items() if "word_scale" in n]
    adapter = [p for n, p in trained.items() if "word_scale" not in n]
    groups = [dict(params=adapter, lr=learning_rate, weight_decay=config["weight_decay"])]
    if scale:
        groups.append(dict(params=scale, lr=config["scale_learning_rate"], weight_decay=0.0))
    optimizer = torch.optim.AdamW(groups)
    size = config["batch_size"]
    batches = [(epoch, start) for epoch in range(config["epochs"]) for start in range(0, len(used), size)]
    total = len(batches) if max_steps is None else min(max_steps, len(batches))
    warmup = max(1, int(config["warmup"] * len(batches)))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(
        (step + 1) / warmup, max(0.0, (len(batches) - step) / max(1, len(batches) - warmup))))
    step, seconds, history = 0, 0.0, []
    partial = folder / "partial.pt"
    if partial.exists():
        saved = torch.load(partial, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("checkpoint belongs to a different run or config")
        for name, value in saved["weights"].items():
            trained[name].data.copy_(value)
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        step, seconds, history = saved["step"], saved["seconds"], saved["history"]
    started, model_tokens = time.perf_counter(), 0
    while step < total:
        epoch, start = batches[step]
        order = list(range(len(used)))
        random.Random(f"{seed}-{epoch}").shuffle(order)
        chosen = [used[n] for n in order[start : start + size]]
        model.train()
        split_seed = f"{seed}-{step}" if model.arm.get("train_resplit") else None
        scores = model(chosen, limit=config["max_tokens"], split_seed=split_seed)
        loss = F.cross_entropy(scores, torch.tensor([item[2][3] for item in chosen], device=scores.device))
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter + scale, 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        step += 1
        history.append(float(loss.detach()))
        if step % config["checkpoint_every"] == 0 and step < total:
            save_atomic(dict(identity=identity, weights={n: p.detach().cpu() for n, p in trained.items()},
                             optimizer=optimizer.state_dict(), schedule=schedule.state_dict(), step=step,
                             seconds=seconds + time.perf_counter() - started, history=history), partial)
    if next(model.parameters()).device.type == "cuda":
        torch.cuda.synchronize()
    seconds += time.perf_counter() - started
    result = dict(identity=identity, steps=step, seconds=seconds, history=history)
    save_atomic(dict(identity=identity, weights={n: p.detach().cpu() for n, p in trained.items()}), folder / "weights.pt")
    save_atomic(result, folder / "train.json")
    partial.unlink(missing_ok=True)
    return result


# Memuat bobot terlatih dan menolak run yang berbeda identitasnya.
def load_run(model, folder):
    saved = torch.load(Path(folder) / "weights.pt", map_location="cpu", weights_only=True)
    if saved["identity"]["arm"] != model.arm:
        raise ValueError("weights belong to a different arm")
    trained = model.trained()
    if set(trained) != set(saved["weights"]):
        raise ValueError("weight names differ")
    for name, value in saved["weights"].items():
        trained[name].data.copy_(value)
    return saved["identity"]


# Mengambil temperature per task dari calibration saja.
def calibrate(items, logits):
    result = {}
    for task in sorted({task for task, _, _ in items}):
        rows = [(l, item[3]) for (t, _, item), l in zip(items, logits) if t == task]
        result[task] = fit_temperature([l for l, _ in rows], [y for _, y in rows])
    return result


# Membandingkan dua arm berpasangan dengan mengambil ulang seed dan contoh bersama-sama.
def compare(first, second, draws, seed=0):
    """first/second: {task: array [seeds, items]}. Returns mean(first - second) and its 95% interval."""
    import numpy

    generator = numpy.random.default_rng(seed)
    tasks = sorted(first)
    difference = {t: numpy.asarray(first[t]) - numpy.asarray(second[t]) for t in tasks}
    seeds = len(difference[tasks[0]])
    values = []
    for _ in range(draws):
        picked = generator.integers(0, seeds, seeds)
        values.append(numpy.mean([
            difference[t][picked][:, generator.integers(0, difference[t].shape[1], difference[t].shape[1])].mean()
            for t in tasks]))
    point = float(numpy.mean([difference[t].mean() for t in tasks]))
    return dict(difference=point, interval95=[float(x) for x in numpy.percentile(values, [2.5, 97.5])])
