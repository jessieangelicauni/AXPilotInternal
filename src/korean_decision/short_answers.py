"""Bare 응/아니 answers after negative questions, tested with the same head as double negation."""

import random

from .cancellation import HELD_OUT, NAMES, SEEN, TEST_EVENTS, build, judge
from .double_negation import EVENTS

# Kata kerja baru; peristiwa dari kedua uji sebelumnya hanya dipakai untuk training dan validation.
FRESH_EVENTS = [tuple(line.split("|")) for line in """
발표를|준비했다|준비한|준비하지
쓰레기를|치웠다|치운|치우지
커튼을|걷었다|걷은|걷지
설거지를|도왔다|도운|돕지
공항에|도착했다|도착한|도착하지
지갑을|주웠다|주운|줍지
벌금을|납부했다|납부한|납부하지
고기를|볶았다|볶은|볶지
영수증을|챙겨왔다|챙겨온|챙겨오지
파일을|저장했다|저장한|저장하지
앱을|설치했다|설치한|설치하지
가게를|열었다|연|열지
사장을|설득했다|설득한|설득하지
라면을|끓였다|끓인|끓이지
피아노를|연주했다|연주한|연주하지
신발을|벗었다|벗은|벗지
계단에서|넘어졌다|넘어진|넘어지지
감기에|걸렸다|걸린|걸리지
마라톤을|완주했다|완주한|완주하지
소식을|전했다|전한|전하지
노트북을|충전했다|충전한|충전하지
바닥을|닦았다|닦은|닦지
고양이를|안았다|안은|안지
모자를|벗겼다|벗긴|벗기지
단어를|외웠다|외운|외우지
호텔에|묵었다|묵은|묵지
도서관에서|공부했다|공부한|공부하지
주소를|입력했다|입력한|입력하지
친구를|초대했다|초대한|초대하지
기부금을|모았다|모은|모으지
강에서|수영했다|수영한|수영하지
접시를|떨어뜨렸다|떨어뜨린|떨어뜨리지
텐트를|쳤다|친|치지
케이크를|나누었다|나눈|나누지
비밀을|털어놓았다|털어놓은|털어놓지
학교에|지각했다|지각한|지각하지
이불을|덮었다|덮은|덮지
면허를|땄다|딴|따지
기차표를|예매했다|예매한|예매하지
휴가를|신청했다|신청한|신청하지
""".strip().splitlines()]

# 안 di ekor "안 그래?" atau pada orang lain bukan negasi yang relevan, jadi menghitung kata negasi gagal.
DIALOGUE_SEEN = {
    "ask_yes": ("A: {s}는 {o} {asked}? B: 응.", 1),
    "ask_no": ("A: {s}는 {o} {asked}? B: [아니].", 0),
    "neg_yes": ("A: {s}는 {o} {short}어? B: 응.", 0),
    "tag_yes": ("A: {s}는 {o} {root}지, 안 그래? B: 응.", 1),
    "other_neg_yes": ("A: {t}는 {o} {plain_short}는데, {s}는 {o} {asked}? B: 응.", 1),
    "other_did_neg_yes": ("A: {t}는 {o} {root}는데, {s}는 {o} {short}어? B: 응.", 0),
}
DIALOGUE_HELD = {
    "neg_no": ("A: {s}는 {o} {short}어? B: [아니].", 1),
    "other_did_neg_no": ("A: {t}는 {o} {root}는데, {s}는 {o} {short}어? B: [아니].", 1),
    "tag_no": ("A: {s}는 {o} {root}지, 안 그래? B: [아니].", 0),
    "other_neg_no": ("A: {t}는 {o} {plain_short}는데, {s}는 {o} {asked}? B: [아니].", 0),
}
ALL_SEEN = {**SEEN, **DIALOGUE_SEEN}
ALL_HELD = {**HELD_OUT, **DIALOGUE_HELD}
FORMS = {**ALL_SEEN, **ALL_HELD}


# Kata benda + 하다 menaruh 안 sebelum 했다 ("참석 안 했다"); kata kerja lain menaruhnya di depan.
def short_negation(past, mark=True):
    word, root = "[안]" if mark else "안", past[:-1]
    if root.endswith("했") and len(root) > 2:
        return f"{root[:-1]} {word} 했"
    before, _, verb = root.rpartition(" ")
    return f"{before} {word} {verb}".strip()


# Membuat contoh kedua masalah; kata kerja setiap split terpisah.
def make_items(split, subjects_per_event, seed):
    old = [e[1:] for e in EVENTS]
    events = {"train": old[:40] + TEST_EVENTS[:30], "validation": old[40:] + TEST_EVENTS[30:], "test": FRESH_EVENTS}[split]
    draw, items = random.Random(f"{seed}-{split}"), []
    for number, event in enumerate(events):
        past = event[1]
        extra = dict(asked=past[:-1] + "어", root=past[:-1], short=short_negation(past), plain_short=short_negation(past, False))
        for _ in range(subjects_per_event):
            subject, other = draw.sample(NAMES[split], 2)
            items += [dict(build(event, subject, other, form, FORMS, extra), event=number) for form in FORMS]
    return items


# Aturan permukaan: jumlah kata negasi genap berarti "ya".
def count_rule(item):
    import re

    text = item["text"][item["start"]:]
    count = len(re.findall(r"않|아니|(?<![가-힣])안(?= )", text))
    return count % 2 == 0


# Kedua masalah harus lulus; percakapan juga harus mengalahkan aturan menghitung.
def judge_both(correct, rule_accuracy, config):
    report = {"decision": "continue", "families": {}}
    for name, family in config["families"].items():
        result = judge(correct, {**config, **family}, list(FORMS), list(ALL_SEEN))
        for model in result["models"].values():
            layer = model["balanced_double"]["cancel"]
            rule = sum(sum(rule_accuracy[f] for f in family[k]) / len(family[k]) for k in ("primary_yes", "primary_no")) / 2
            model["count_rule"] = rule
            model["passed"] = model["passed"] and layer - rule >= config["minimum_gain"]
            if not model["passed"]:
                report["decision"] = result["decision"] = "stop"
        report["families"][name] = result
    return report
