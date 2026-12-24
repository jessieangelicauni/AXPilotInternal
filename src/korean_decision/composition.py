"""Equal-data tests of negation composition: every head trains on the same composed examples."""

import random
import re

from .cancellation import NAMES, build
from .short_answers import DIALOGUE_HELD, DIALOGUE_SEEN, short_negation

# Empat negasi dalam dan empat negasi luar; tanda [] menandai negasi yang relevan.
INNER = ("short", "long", "cannot", "never")
OUTER = {
    "not_that": "{adn} 것은 [아니]다",
    "not_true": "{fin}는 말은 사실이 [아니]다",
    "false": "{fin}는 말은 [거짓]이다",
    "wrong": "{fin}는 말은 [틀렸]다",
}
PAIRS = [(i, o) for i in INNER for o in OUTER]
NEGATORS = re.compile(r"않|못|없|아니|거짓|틀렸|(?<![가-힣])안(?= )")
WORDS = ("안", "않", "못", "없", "아니", "거짓", "틀렸")


# Bentuk akhir dan bentuk penjelas dari satu negasi dalam.
def inner_forms(event, kind, mark):
    _, past, adn, ji = event
    left, right = ("[", "]") if mark else ("", "")
    if kind == "short":
        # "참석한" menjadi "참석 안 한"; kata kerja lain mendapat 안 di depan.
        noun = past.endswith("했다") and len(past) > 3
        modifier = f"{adn[:-1]} {left}안{right} 한" if noun else f"{left}안{right} {adn}"
        return short_negation(past, mark) + "다", modifier
    if kind == "never":
        return f"{adn} 적이 {left}없{right}다", f"{adn} 적이 {left}없{right}는"
    if kind == "cannot":
        return f"{ji} {left}못{right}했다", f"{ji} {left}못{right}한"
    return f"{ji} {left}않{right}았다", f"{ji} {left}않{right}은"


# Menyusun semua bentuk untuk satu peristiwa; kunci menyatakan kelompoknya.
def forms_for(event):
    """Return {(group, name): (template, label)} for one event."""
    _, past, adn, _ = event
    forms = {
        ("one", "plain"): ("{s}는 {o} " + past + ".", 1),
        ("one", "fact"): ("{s}가 {o} " + adn + " 것은 사실이다.", 1),
        ("one", "claim"): ("{s}가 {o} " + past + "는 말은 사실이다.", 1),
        ("one", "both_did"): ("{s}는 {o} " + past[:-1] + "고 {t}도 {o} " + past + ".", 1),
    }
    # Satu negasi luar atas kalimat positif.
    outer = {o: "{s}가 {o} " + text.replace("{adn}", adn).replace("{fin}", past) + "." for o, text in OUTER.items()}
    for o, text in outer.items():
        forms["one", "outer_" + o] = (text, 0)
    for i in INNER:
        fin, mod = inner_forms(event, i, True)
        other = inner_forms(event, i, False)[0]
        forms["one", "inner_" + i] = ("{s}는 {o} " + fin + ".", 0)
        forms["one", "inner_fact_" + i] = ("{s}가 {o} " + mod + " 것은 사실이다.", 0)
        forms["one", "inner_claim_" + i] = ("{s}가 {o} " + fin + "는 말은 사실이다.", 0)
        # Negasi orang lain, di depan dan di belakang.
        forms["one", "other_first_" + i] = ("{t}는 {o} " + other[:-1] + "지만 {s}는 {o} " + past + ".", 1)
        forms["one", "other_last_" + i] = ("{s}는 {o} " + past[:-1] + "지만 {t}는 {o} " + other + ".", 1)
        forms["one", "self_first_" + i] = ("{s}는 {o} " + fin[:-1] + "지만 {t}는 {o} " + past + ".", 0)
        forms["one", "self_last_" + i] = ("{t}는 {o} " + past[:-1] + "지만 {s}는 {o} " + fin + ".", 0)
        forms["triple", i] = ("{s}가 {o} " + fin + "는 말은 사실이 [아니]라는 말은 [거짓]이다.", 0)
        for o, text in OUTER.items():
            # Dua negasi relevan, lalu pasangan sepadan yang hanya memuat satu negasi relevan.
            composed = "{s}가 {o} " + text.replace("{adn}", mod).replace("{fin}", fin) + "."
            forms["composed", f"{i}+{o}"] = (composed, 1)
            forms["matched", f"{i}+{o}"] = ("{t}는 {o} " + other[:-1] + "고, " + outer[o], 0)
    extra = dict(asked=past[:-1] + "어", root=past[:-1], short=short_negation(past), plain_short=short_negation(past, False))
    for name, (text, label) in {**DIALOGUE_SEEN, **DIALOGUE_HELD}.items():
        group = "talk_one" if name in DIALOGUE_SEEN else "talk_composed" if label else "talk_matched"
        # Bagian yang bergantung pada kata kerja diisi sekarang; nama orang diisi oleh build().
        forms[group, name] = (text.format(s="{s}", t="{t}", o="{o}", **extra), label)
    return forms


# Mengambil jumlah bentuk per kelompok untuk setiap kata kerja; None berarti semua bentuk.
def make_items(events, names, amounts, seed):
    draw, items = random.Random(seed), []
    for number, event in enumerate(events):
        forms, chosen = forms_for(event), []
        for group, amount in amounts.items():
            keys = [k for k in forms if k[0] == group]
            chosen += keys if amount is None else draw.sample(keys, amount)
        for group, name in chosen:
            subject, other = draw.sample(NAMES[names], 2)
            item = build(event, subject, other, name, {name: forms[group, name]})
            # Kata negasi yang tidak relevan juga diberi label, karena head memisahkan "negasi" dari "relevan".
            others = [m.span() for m in NEGATORS.finditer(item["text"]) if m.start() >= item["start"] and m.span() not in item["spans"]]
            items.append(dict(item, others=others, group=group, event=number))
    return items


# Fold ke-k menahan empat pasangan; setiap bentuk dalam dan luar tetap muncul di pasangan lain.
def held_pairs(fold):
    outer = list(OUTER)
    return {f"{i}+{outer[(n + fold) % 4]}" for n, i in enumerate(INNER)}


# Menentukan contoh training untuk satu uji; semua head menerima daftar yang sama.
def training_rows(items, test, fold=0, count=None, seed=0):
    """Test A: no composed text. B: unseen pairs. C_talk / C_text: composed text in the other problem only.
    D: `count` composed texts. The same rule is applied to validation texts."""
    rows = []
    for n, item in enumerate(items):
        group, name = item["group"], item["form"]
        if group == "triple":
            continue
        if test == "B" and (group == "talk_composed" or group in ("composed", "matched") and name in held_pairs(fold)):
            continue
        if test in ("A", "D") and group in ("composed", "talk_composed") or test == "C_talk" and group == "talk_composed":
            continue
        if test == "C_text" and group == "composed":
            continue
        rows.append(n)
    if test == "D":
        pool = [n for n, item in enumerate(items) if item["group"] == "composed"]
        rows += random.Random(f"{seed}-{count}").sample(pool, min(count, len(pool)))
    return rows


# Balanced accuracy per kata kerja: rata-rata kelompok "ya" dan kelompok "tidak".
def balanced(items, right, yes, no, names=None):
    """Return one score per event over the chosen groups, optionally limited to some form names."""
    events = max(i["event"] for i in items) + 1
    cells = [([], []) for _ in range(events)]
    for item, value in zip(items, right):
        if names is None or item["form"] in names:
            if item["group"] == yes:
                cells[item["event"]][0].append(value)
            elif item["group"] == no:
                cells[item["event"]][1].append(value)
    return [(sum(a) / len(a) + sum(b) / len(b)) / 2 for a, b in cells]


# Selisih berpasangan dengan bootstrap yang mengambil ulang seed dan kata kerja.
def paired_gain(layer, control, draws, seed):
    """layer and control are [seed][event] scores."""
    import numpy

    gap = numpy.asarray(layer) - numpy.asarray(control)
    generator = numpy.random.default_rng(seed)
    seeds, events = gap.shape
    means = [gap[generator.integers(0, seeds, seeds)][:, generator.integers(0, events, events)].mean() for _ in range(draws)]
    low, high = numpy.percentile(means, [2.5, 97.5])
    return dict(gain=float(gap.mean()), interval95=[float(low), float(high)])


# Menerapkan aturan yang di-commit; setiap uji dibandingkan dengan kedua head pembanding.
def judge(scores, seen, config):
    """scores[model][test][arm] is [seed][event]; seen[model][arm] is accuracy on seen forms in test A."""
    report = {"tests": {}}
    for model, tests in scores.items():
        for test, arms in tests.items():
            need = config["minimum_gain"][test]
            gains = {arm: paired_gain(arms["cancel"], arms[arm], config["bootstrap_draws"], config["bootstrap_seed"])
                     for arm in arms if arm != "cancel"}
            ok = all(gains[c]["gain"] >= need and gains[c]["interval95"][0] > 0 for c in config["controls"])
            means = {arm: sum(map(sum, v)) / sum(map(len, v)) for arm, v in arms.items()}
            report["tests"].setdefault(test, {})[model] = dict(passed=ok, accuracy=means, gains=gains)
    report["seen_drop"] = {m: {c: v[c] - v["cancel"] for c in config["controls"]} for m, v in seen.items()}
    kept = all(d <= config["maximum_seen_drop"] for m in report["seen_drop"].values() for d in m.values())
    passed = {t: all(m["passed"] for m in v.values()) for t, v in report["tests"].items()}
    report["guardrail"] = kept
    # Uji yang tidak dijalankan tidak diberi keputusan.
    parts = {"A": ("A_text",), "A_talk": ("A_talk",), "B": ("B",), "C": ("C_talk", "C_text"), "E": ("E",)}
    report["passed"] = {t: all(passed[p] for p in need) and (kept or t not in ("A", "A_talk"))
                        for t, need in parts.items() if all(p in passed for p in need)}
    return report
