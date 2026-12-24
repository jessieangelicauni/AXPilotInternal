"""Small heads that compose negation on frozen features, trained without double negation."""

import torch
import torch.nn.functional as F
from torch import nn

from .double_negation import EVENTS

# Kata kerja test tidak pernah muncul dalam training atau validation.
TEST_EVENTS = [tuple(line.split("|")) for line in """
강연을|들었다|들은|듣지
의자를|고쳤다|고친|고치지
사진을|찍었다|찍은|찍지
노래를|불렀다|부른|부르지
빵을|구웠다|구운|굽지
옷을|갈아입었다|갈아입은|갈아입지
머리를|잘랐다|자른|자르지
그림을|그렸다|그린|그리지
나무를|심었다|심은|심지
짐을|옮겼다|옮긴|옮기지
전화를|걸었다|건|걸지
영어를|배웠다|배운|배우지
메일을|읽었다|읽은|읽지
방을|청소했다|청소한|청소하지
강아지를|입양했다|입양한|입양하지
비행기를|탔다|탄|타지
대회에서|우승했다|우승한|우승하지
회원으로|가입했다|가입한|가입하지
구독을|해지했다|해지한|해지하지
택배를|뜯었다|뜯은|뜯지
창고를|비웠다|비운|비우지
일기를|썼다|쓴|쓰지
선물을|골랐다|고른|고르지
물을|마셨다|마신|마시지
컴퓨터를|켰다|켠|켜지
자전거를|빌렸다|빌린|빌리지
손을|씻었다|씻은|씻지
벽을|칠했다|칠한|칠하지
가방을|메었다|멘|메지
상자를|묶었다|묶은|묶지
신문을|버렸다|버린|버리지
길을|건넜다|건넌|건너지
산에|올랐다|오른|오르지
주식에|투자했다|투자한|투자하지
논문을|번역했다|번역한|번역하지
기계를|멈추었다|멈춘|멈추지
화분을|깨뜨렸다|깨뜨린|깨뜨리지
열쇠를|숨겼다|숨긴|숨기지
우산을|챙겼다|챙긴|챙기지
음식을|주문했다|주문한|주문하지
""".strip().splitlines()]
NAMES = {"train": "민수 지우 현서 서아 은서 태호 수지 영재 미주 준서 유나 진우".split(),
         "validation": "세라 보라 민지 재희".split(), "calibration": "재호 은지 영수 지아".split(),
         # Daftar panjang untuk training besar, agar head belajar mencocokkan orang dan bukan menghafal nama.
         "train_many": """민수 지우 현서 서아 은서 태호 수지 영재 미주 준서 유나 진우 하나 지호 민호 서우 예나 도하 시우 은호 재이 태리 수아 지유
         민주 윤아 현우 준호 상호 경미 영미 순이 철수 영희 동수 미나 가희 나래 다해 라희 보미 세나 아라 유리 주아 채아 태희 해나 혜미 효주""".split(),
         "test": "소라 윤서 경수 혜리 승호 나미 은주 상우".split()}

# Tanda [] menandai negasi yang mengenai peristiwa yang ditanyakan; negasi orang lain tidak ditandai.
SEEN = {
    "plain": ("{s}는 {o} {past}.", 1),
    "single": ("{s}는 {o} {ji} [않]았다.", 0),
    "affirm_fact": ("{s}가 {o} {adn} 것은 사실이다.", 1),
    "affirm_claim": ("{s}가 {o} {past}는 말은 사실이다.", 1),
    "single_outer_cleft": ("{s}가 {o} {adn} 것은 [아니]다.", 0),
    "single_outer_claim": ("{s}가 {o} {past}는 말은 사실이 [아니]다.", 0),
    "single_inner_fact": ("{s}가 {o} {ji} [않]은 것은 사실이다.", 0),
    "both_did": ("{s}는 {o} {and_} {t}도 {o} {past}.", 1),
    "other_not_first": ("{t}는 {o} {ji} 않았지만 {s}는 {o} {past}.", 1),
    "other_not_last": ("{s}는 {o} {but} {t}는 {o} {ji} 않았다.", 1),
    "self_not_first": ("{s}는 {o} {ji} [않]았지만 {t}는 {o} {past}.", 0),
    "self_not_last": ("{t}는 {o} {but} {s}는 {o} {ji} [않]았다.", 0),
}
HELD_OUT = {
    "double_cleft": ("{s}가 {o} {ji} [않]은 것은 [아니]다.", 1),
    "double_claim": ("{s}가 {o} {ji} [않]았다는 말은 사실이 [아니]다.", 1),
    "both_not_first": ("{s}는 {o} {ji} [않]았고 {t}도 {o} {ji} 않았다.", 0),
    "both_not_last": ("{t}는 {o} {ji} 않았고 {s}도 {o} {ji} [않]았다.", 0),
    "triple": ("{s}가 {o} {ji} [않]은 것이 [아니]라는 말은 사실이 [아니]다.", 0),
}


# Menyusun satu contoh serta posisi karakter dari negasi yang relevan.
def build(event, subject, other, form, forms=None, extra=None):
    thing, past, adn, ji = event
    template, label = (forms or {**SEEN, **HELD_OUT})[form]
    # Potongan tambahan dapat memuat tanda [] sendiri, misalnya "[안]".
    marked = template.format(**(extra or {}), s=subject, t=other, o=thing, past=past, adn=adn, ji=ji,
                             but=past[:-1] + "지만", and_=past[:-1] + "고")
    prefix = f"질문: {subject}는 {thing} {past[:-1]}습니까?\n글: "
    text, spans = prefix, []
    for number, part in enumerate(marked.replace("]", "[").split("[")):
        # Potongan bernomor ganjil berada di antara tanda kurung.
        if number % 2:
            spans.append((len(text), len(text) + len(part)))
        text += part
    return dict(text=text, start=len(prefix), spans=spans, label=label, form=form)


# Membagi peristiwa sebelum membuat kalimat, sehingga kata kerja test benar-benar baru.
def make_items(split, subjects_per_event, seed):
    import random

    draw = random.Random(f"{seed}-{split}")
    events = {"train": [e[1:] for e in EVENTS[:40]], "validation": [e[1:] for e in EVENTS[40:]], "test": TEST_EVENTS}[split]
    items = []
    for number, event in enumerate(events):
        for _ in range(subjects_per_event):
            subject, other = draw.sample(NAMES[split], 2)
            for form in {**SEEN, **HELD_OUT}:
                items.append(dict(build(event, subject, other, form), event=number))
    return items


# Menghitung fitur beku token kalimat; pertanyaan dibaca lebih dahulu oleh model.
@torch.no_grad()
def encode(model, tokenizer, items, batch_size=16, dtype=torch.float32):
    features = targets = mask = None
    # Encoder memerlukan token khusus; posisinya (0, 0) sehingga tidak pernah masuk ke head.
    special = not hasattr(model, "lm_head")
    rows = [tokenizer(i["text"], add_special_tokens=special, return_offsets_mapping=True) for i in items]
    width = max(sum(end > item["start"] for _, end in row["offset_mapping"]) for item, row in zip(items, rows))
    order = sorted(range(len(items)), key=lambda n: len(rows[n]["input_ids"]))
    for begin in range(0, len(order), batch_size):
        batch = order[begin:begin + batch_size]
        longest = max(len(rows[n]["input_ids"]) for n in batch)
        ids = torch.zeros(len(batch), longest, dtype=torch.long)
        seen = torch.zeros_like(ids)
        for k, n in enumerate(batch):
            ids[k, :len(rows[n]["input_ids"])] = torch.tensor(rows[n]["input_ids"])
            seen[k, :len(rows[n]["input_ids"])] = 1
        device = next(model.parameters()).device
        # Model bahasa menyimpan backbone di `.model`; encoder Korea dipanggil langsung.
        if hasattr(model, "lm_head"):
            output = model.model(input_ids=ids.to(device), attention_mask=seen.to(device), use_cache=False)
        else:
            output = model(input_ids=ids.to(device), attention_mask=seen.to(device))
        hidden = output.last_hidden_state
        hidden = hidden.float().cpu()
        if features is None:
            features = torch.zeros(len(items), width, hidden.shape[-1], dtype=dtype)
            targets, mask = torch.zeros(len(items), width), torch.zeros(len(items), width, dtype=torch.bool)
        for k, n in enumerate(batch):
            keep = [p for p, (_, end) in enumerate(rows[n]["offset_mapping"]) if end > items[n]["start"]]
            features[n, :len(keep)] = hidden[k, keep].to(dtype)
            mask[n, :len(keep)] = True
            for p, position in enumerate(keep):
                left, right = rows[n]["offset_mapping"][position]
                relevant = any(left < b and right > a for a, b in items[n]["spans"])
                other = any(left < b and right > a for a, b in items[n].get("others", []))
                # Dengan daftar "others", 2 berarti relevan dan 1 berarti kata negasi yang tidak relevan.
                targets[n, p] = (2 if relevant else int(other)) if "others" in items[n] else int(relevant)
            if (targets[n] >= (2 if "others" in items[n] else 1)).sum() < len(items[n]["spans"]):
                raise ValueError("a negator has no token: " + items[n]["text"])
    return features, mask, targets, torch.tensor([float(i["label"]) for i in items])


class NegationHead(nn.Module):
    """One detector and one pooled summary; only the way they are combined differs by kind."""

    # Lebar MLP dipilih agar jumlah parameter antarjenis hampir sama.
    def __init__(self, size, kind, width=64):
        super().__init__()
        self.kind = kind
        self.norm, self.project = nn.LayerNorm(size), nn.Linear(size, width)
        self.attend, self.detect = nn.Linear(width, 1), nn.Linear(width, 1)
        inputs = 2 * width + 1 if kind == "learned" else width
        hidden = width if kind == "learned" else 2 * width
        # Jenis product meniru QuasiNet: delapan hasil kali dengan kekuatan pembalikan yang dipelajari.
        outputs = 8 if kind == "product" else 1
        self.decide = nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))
        if kind == "product":
            self.strength = nn.Parameter(torch.randn(outputs))

    # Jenis cancel mengalikan (1 - 2q); dua negasi yang pasti menghasilkan tepat +1.
    def forward(self, features, mask):
        token = F.gelu(self.project(self.norm(features.float())))
        weight = self.attend(token).squeeze(-1).masked_fill(~mask, -1e4).softmax(-1)
        summary = (weight[..., None] * token).sum(1)
        detected = self.detect(token).squeeze(-1)
        q = detected.sigmoid() * mask
        if self.kind == "learned":
            # Jumlah, bukan rata-rata, supaya head ini dapat menghitung banyaknya negasi.
            summary = torch.cat([summary, (q[..., None] * token).sum(1), q.sum(1, keepdim=True)], -1)
        if self.kind == "product":
            factor = (1 - 2 * q[..., None] * self.strength.sigmoid()).prod(1)
            return (self.decide(summary) * factor).sum(-1), detected
        logit = self.decide(summary).squeeze(-1)
        return (logit * (1 - 2 * q).prod(1) if self.kind == "cancel" else logit), detected


# Loss jawaban ditambah loss deteksi negasi; semua jenis menerima label yang sama.
def head_loss(head, data, label_weight):
    features, mask, targets, labels = data
    logit, detected = head(features, mask)
    # Bobot 5 mengimbangi sedikitnya token negasi.
    found = F.binary_cross_entropy_with_logits(detected[mask], targets[mask], pos_weight=torch.tensor(5.0, device=logit.device))
    return F.binary_cross_entropy_with_logits(logit, labels) + label_weight * found


# Melatih satu head dan mengembalikan epoch terbaik menurut validation tanpa negasi ganda.
def train_head(train, validation, kind, rate, seed, config, make=None, measure=None):
    torch.manual_seed(seed)
    head, measure = (make or NegationHead)(train[0].shape[-1], kind), measure or head_loss
    head = head.to(train[0].device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=rate, weight_decay=config["weight_decay"])
    best, saved, waited = float("inf"), None, 0
    for _ in range(config["epochs"]):
        head.train()
        for batch in torch.randperm(len(train[3])).split(config["batch_size"]):
            optimizer.zero_grad()
            measure(head, [x[batch] for x in train], config["label_weight"]).backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
        head.eval()
        with torch.no_grad():
            loss = float(measure(head, validation, config["label_weight"]))
        if loss < best - 1e-4:
            best, waited = loss, 0
            saved = {k: v.clone() for k, v in head.state_dict().items()}
        else:
            waited += 1
            if waited == config["patience"]:
                break
    head.load_state_dict(saved)
    return head, best


# Menerapkan aturan yang di-commit pada tabel benar/salah [arm][seed][event][form].
def judge(correct, config, forms=None, seen_forms=None):
    import numpy

    forms, seen_forms = forms or list(SEEN) + list(HELD_OUT), seen_forms or list(SEEN)
    yes, no = [forms.index(f) for f in config["primary_yes"]], [forms.index(f) for f in config["primary_no"]]
    seen = [forms.index(f) for f in seen_forms]
    generator = numpy.random.default_rng(config["bootstrap_seed"])
    result = {}
    for model, arms in correct.items():
        # Rata-rata antar-seed lebih dahulu; interval mengambil ulang peristiwa.
        table = {arm: numpy.asarray(v, dtype=float).mean(0) for arm, v in arms.items()}
        primary = {arm: (t[:, yes].mean(1) + t[:, no].mean(1)) / 2 for arm, t in table.items()}
        count = len(primary["cancel"])
        picks = generator.integers(0, count, (config["bootstrap_draws"], count))
        gains, passed = {}, True
        for control in config["controls"]:
            gain = primary["cancel"] - primary[control]
            low, high = numpy.percentile(gain[picks].mean(1), [2.5, 97.5])
            drop = table[control][:, seen].mean() - table["cancel"][:, seen].mean()
            ok = bool(gain.mean() >= config["minimum_gain"] and low > 0 and drop <= config["maximum_seen_drop"])
            gains[control] = dict(gain=float(gain.mean()), interval95=[float(low), float(high)], seen_drop=float(drop), passed=ok)
            passed = passed and ok
        result[model] = dict(
            passed=passed, gains=gains,
            balanced_double={arm: float(v.mean()) for arm, v in primary.items()},
            balanced_double_by_seed={arm: [float((numpy.asarray(s, dtype=float)[:, yes].mean() + numpy.asarray(s, dtype=float)[:, no].mean()) / 2)
                                           for s in v] for arm, v in arms.items()},
            seen_forms={arm: float(t[:, seen].mean()) for arm, t in table.items()},
            by_form={arm: {f: float(t[:, n].mean()) for n, f in enumerate(forms)} for arm, t in table.items()})
    return dict(decision="continue" if all(m["passed"] for m in result.values()) else "stop", models=result)
