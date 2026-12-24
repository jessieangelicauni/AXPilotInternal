"""No-training stop test: token re-splits versus decay in hybrid and attention-only models."""

import math
import random
import torch
from .prompts import get_label_ids, prompt_segments
from .word_memory import install_word_memory, word_layout_for, word_sum
from .words import byte_vocabulary, resplit, token_bytes, word_layout

TOPICS = ["IT과학", "경제", "사회", "생활문화", "세계", "스포츠", "정치"]


# Mengubah baris train resmi menjadi passage, pertanyaan, pilihan, dan label.
def make_item(task, row):
    if task == "ynat":
        return row["title"], "이 기사 제목의 주제는 무엇입니까?", list(TOPICS), row["label"]
    if task == "nli":
        question = "다음 문장은 참입니까? " + row["hypothesis"]
        return row["premise"], question, ["참", "알 수 없음", "거짓"], row["label"]
    if task == "boolq":
        return row["paragraph"], row["question"], ["아니요", "예"], row["label"]
    if task == "wic":
        state = row["context_1"] + "\n" + row["context_2"]
        question = f"두 문장에서 '{row['word']}'의 의미가 같습니까?"
        return state, question, ["아니요", "예"], int(row["label"])
    if task == "copa":
        options = [row["alternative_1"], row["alternative_2"]]
        return row["premise"], f"이 문장의 {row['question']}은 무엇입니까?", options, row["label"]
    raise ValueError("unknown task")


# Menandai token yang seluruhnya berada dalam teks Korea; templat dan huruf opsi tidak dipecah.
def encode_item(tokenizer, item, max_tokens):
    state, question, options, _ = item
    prompt, spans = prompt_segments(state, question, options)
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    if len(ids) > max_tokens:
        return None
    allowed = [any(left <= a and b <= right for left, right in spans)
               for a, b in encoded["offset_mapping"]]
    return ids, allowed


# Mengambil contoh yang sama untuk kedua model; contoh terlalu panjang dilewati, bukan dipotong.
def choose_items(rows, task, tokenizers, count, max_tokens, seed):
    order = list(range(len(rows)))
    random.Random(f"{seed}-{task}").shuffle(order)
    chosen = []
    for index in order:
        item = make_item(task, rows[index])
        if len(set(item[2])) == len(item[2]) and all(
            encode_item(tokenizer, item, max_tokens) for tokenizer in tokenizers
        ):
            chosen.append((index, item))
        if len(chosen) == count:
            return chosen
    raise ValueError("not enough short items for " + task)


# Menghitung total per kata pada satu layer; kata tanpa token bernilai nol.
def layer_totals(values, word_ids, size):
    totals = values.new_zeros(size, values.shape[-1])
    return totals.index_add(0, word_ids[0], values[0])


class SplitProbe:
    # Membungkus satu model beku; hybrid mendapat jalur diagnostik pada gate per layer.
    def __init__(self, model, tokenizer, hybrid):
        self.model, self.tokenizer, self.hybrid = model.eval(), tokenizer, hybrid
        self.vocabulary = byte_vocabulary(tokenizer)
        self.labels = get_label_ids(tokenizer)
        self.context = install_word_memory(model, "token") if hybrid else None
        self.device = next(model.parameters()).device

    # Membaca logit huruf pilihan pada token terakhir tanpa generate().
    @torch.no_grad()
    def logits(self, ids, options, override=None):
        tokens = torch.tensor([ids], device=self.device)
        if self.hybrid:
            with word_layout_for(self.context, override=override):
                output = self.model(input_ids=tokens, use_cache=False, logits_to_keep=1)
        else:
            output = self.model(input_ids=tokens, use_cache=False, logits_to_keep=1)
        return output.logits[0, -1, self.labels[:options]].float().cpu()

    # Mencatat total peluruhan dan penulisan tiap kata dari pemisahan token asli.
    def record(self, word_ids, size):
        stored = {}

        def override(layer, log_decay, beta):
            keep = torch.log1p(-beta.float().clamp(max=1 - 1e-6))
            stored[layer] = (layer_totals(log_decay, word_ids, size), layer_totals(keep, word_ids, size))
            return log_decay, beta

        return stored, override

    # Mengembalikan total asli per kata; mode shifted memasang koreksi yang sama pada kata lain.
    def restore(self, stored, word_ids, size, changed, *, write=False, moved=None):
        def factor(original, current):
            ratio = torch.where((original != 0) & (current != 0), original / current, torch.ones_like(current))
            result = torch.ones_like(ratio)
            result[changed if moved is None else moved] = ratio[changed]
            return result[word_ids]

        def override(layer, log_decay, beta):
            original_decay, original_keep = stored[layer]
            new_decay = log_decay * factor(original_decay, layer_totals(log_decay, word_ids, size))
            if not write:
                return new_decay, beta
            keep = torch.log1p(-beta.float().clamp(max=1 - 1e-6))
            new_keep = keep * factor(original_keep, layer_totals(keep, word_ids, size))
            return new_decay, -torch.expm1(new_keep)

        return override

    # Menjalankan semua kondisi untuk satu contoh.
    def run(self, item, max_tokens, seeds, rate):
        ids, allowed = encode_item(self.tokenizer, item, max_tokens)
        pieces = token_bytes(self.tokenizer, ids)
        words, _ = word_layout(pieces)
        size, options = words[-1] + 2, len(item[2])
        result = {"tokens": len(ids), "original": None, "splits": []}
        stored, override = self.record(torch.tensor([words], device=self.device), size) if self.hybrid else ({}, None)
        result["original"] = self.logits(ids, options, override).tolist()
        for seed in seeds:
            new_ids, count = resplit(ids, pieces, allowed, self.vocabulary, rate=rate, seed=seed)
            new_words, _ = word_layout(token_bytes(self.tokenizer, new_ids))
            entry = {"added": len(new_ids) - len(ids), "resplit": self.logits(new_ids, options).tolist()}
            if self.hybrid:
                before = [words.count(w) for w in range(size)]
                after = [new_words.count(w) for w in range(size)]
                changed = [w for w in range(size) if before[w] != after[w] and before[w]]
                same = [w for w in range(size) if before[w] == after[w] and before[w]]
                random.Random(seed).shuffle(same)
                used = changed[: len(same)]
                layout = torch.tensor([new_words], device=self.device)
                entry["decay"] = self.logits(new_ids, options, self.restore(stored, layout, size, changed)).tolist()
                entry["decay_write"] = self.logits(
                    new_ids, options, self.restore(stored, layout, size, changed, write=True)).tolist()
                entry["wrong_words"] = self.logits(
                    new_ids, options, self.restore(stored, layout, size, used, moved=same[: len(used)])).tolist()
            result["splits"].append(entry)
        return result


# Mencari satu temperature per task pada token asli agar keyakinan dua model sebanding.
def fit_temperature(logits, labels):
    logits, labels = torch.tensor(logits), torch.tensor(labels)
    grid = torch.logspace(-1, 1.5, 400)
    losses = torch.stack([torch.nn.functional.cross_entropy(logits / t, labels) for t in grid])
    return float(grid[losses.argmin()])


# Mengukur perubahan distribusi jawaban; nilai nol berarti tidak ada perubahan.
def js_divergence(first, second, temperature):
    p = (torch.tensor(first, dtype=torch.float64) / temperature).softmax(-1)
    q = (torch.tensor(second, dtype=torch.float64) / temperature).softmax(-1)
    middle = (p + q) / 2
    value = ((p * (p / middle).log()).sum() + (q * (q / middle).log()).sum()) / 2
    return max(0.0, float(value))


# Merangkum aturan yang sudah ditetapkan; bootstrap mengambil ulang contoh di dalam tiap task.
def judge(records, config):
    import numpy

    arms = ("resplit", "decay", "decay_write", "wrong_words")
    table, details = {}, {}
    for task in config["tasks"]:
        rows = [r for r in records if r["task"] == task]
        labels = [r["label"] for r in rows]
        for model in ("hybrid", "attention"):
            clean = [r[model]["original"] for r in rows]
            temperature = fit_temperature(clean, labels)
            spread = float(numpy.std([[x - sum(l) / len(l) for x in l] for l in clean]))
            details[f"{task}/{model}"] = {
                "accuracy": sum(max(range(len(l)), key=l.__getitem__) == y for l, y in zip(clean, labels)) / len(rows),
                "temperature": temperature,
                "logit_shift_over_spread": float(numpy.sqrt(numpy.mean([
                    (a - sum(s["resplit"]) / len(l) - b + sum(l) / len(l)) ** 2
                    for r, l in zip(rows, clean) for s in r[model]["splits"]
                    for a, b in zip(s["resplit"], l)]))) / spread,
                "added_tokens": sum(s["added"] for r in rows for s in r[model]["splits"]) / len(rows) / len(rows[0][model]["splits"]),
                "answer_flips": sum(
                    max(range(len(l)), key=l.__getitem__) != max(range(len(l)), key=s["resplit"].__getitem__)
                    for r, l in zip(rows, clean) for s in r[model]["splits"]) / len(rows) / len(rows[0][model]["splits"]),
            }
            for arm in arms if model == "hybrid" else arms[:1]:
                table[task, model, arm] = numpy.array([
                    sum(js_divergence(l, s[arm], temperature) for s in r[model]["splits"]) / len(r[model]["splits"])
                    for r, l in zip(rows, clean)])

    # Menghitung semua besaran keputusan dari indeks contoh yang sama antar-kondisi.
    def quantities(pick):
        mean = lambda model, arm: float(numpy.mean([table[t, model, arm][pick[t]].mean() for t in config["tasks"]]))
        base = mean("hybrid", "resplit")
        reductions = {arm: 1 - mean("hybrid", arm) / base for arm in arms[1:]}
        return dict(ratio=base / mean("attention", "resplit"), hybrid=base, attention=mean("attention", "resplit"),
                    specific=reductions["decay"] - reductions["wrong_words"],
                    **{"reduction_" + k: v for k, v in reductions.items()})

    counts = {t: len(table[t, "hybrid", "resplit"]) for t in config["tasks"]}
    point = quantities({t: numpy.arange(n) for t, n in counts.items()})
    generator = numpy.random.default_rng(config["bootstrap_seed"])
    draws = [quantities({t: generator.integers(0, n, n) for t, n in counts.items()})
             for _ in range(config["bootstrap_draws"])]
    interval = {k: [float(x) for x in numpy.percentile([d[k] for d in draws], [2.5, 97.5])] for k in point}
    rules = {
        "gap": interval["ratio"][0] > 1,
        "cause": point["reduction_decay"] >= config["minimum_reduction"] and interval["reduction_decay"][0] > 0,
        "specific": interval["specific"][0] > 0,
    }
    if not all(math.isfinite(v) for v in point.values()):
        raise FloatingPointError("non-finite stop-test result")
    return {"point": point, "interval95": interval, "rules": rules, "passed": all(rules.values()),
            "tasks": details, "items": counts,
            "task_js": {f"{t}/{m}/{a}": float(v.mean()) for (t, m, a), v in table.items()}}
