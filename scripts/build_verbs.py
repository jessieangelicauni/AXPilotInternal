"""Build the verb lists of the final test from the UD Korean Kaist treebank (CC BY-SA 4.0).

Needs kiwipiepy and pyarrow. No step is manual: pairs come from the treebank, endings from a
morphological generator, and every form is analysed again before it is accepted.
"""

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path
from kiwipiepy import Kiwi
import pyarrow.parquet as parquet
from korean_decision.cancellation import TEST_EVENTS
from korean_decision.double_negation import EVENTS
from korean_decision.short_answers import FRESH_EVENTS

REVISION = "cbd383da6c09e4d79342b531a3abf92ba8f1ca47"
# Kata kerja bantu, kata kerja pikiran dan perasaan, serta kata kerja yang tidak menyatakan peristiwa selesai.
SKIP = set("""하 되 있 없 않 못하 말 가지 지니 위하 대하 통하 의하 따르 보이 알 모르 생각하 원하 바라 믿 싫어하 좋아하 사랑하 의미하
뜻하 나타내 이루 두 관하 인하 비하 향하 당하 시키 느끼 기대하 희망하 의심하 부정하 반대하 거부하 거절하 금지하 중단하 포기하 피하 막 잃 면하
필요하 포함하 차지하 띠 갖 비롯하 겪 유지하 계속하 요하 요구하 삼 이용하 살 지나 마치 반영하 의존하 상징하 구성하 형성하 해당하 속하 놓치 잊 그만두 끊 거두 꺼리 삼가
치루 데리 삐 위시하 늘 울 나오""".split())


# Membaca pasangan objek dan kata kerja yang berdampingan, beserta frekuensinya.
def read_pairs(folder):
    pairs = collections.Counter()
    for split in ("train", "dev", "test"):
        for row in parquet.read_table(folder / (split + ".parquet"), columns=["lemmas", "xpos"]).to_pylist():
            words = list(zip(row["lemmas"], row["xpos"]))
            for (left, left_tag), (right, right_tag) in zip(words, words[1:]):
                noun, tags = left.split("+"), left_tag.split("+")
                verb, verb_tags = right.split("+"), right_tag.split("+")
                if tags not in (["ncn", "jco"], ["ncpa", "jco"]) or len(noun) != 2 or len(noun[0]) < 2 \
                        or not all("가" <= c <= "힣" for c in noun[0]):
                    continue
                if verb_tags[0] == "pvg":
                    pairs[noun[0], verb[0]] += 1
                elif verb_tags[:2] == ["ncpa", "xsv"] and verb[1] == "하":
                    pairs[noun[0], verb[0] + "하"] += 1
    return pairs


# Membentuk bentuk lampau, penjelas, dan -지; bentuk yang tidak terbaca kembali sebagai akar yang sama ditolak.
def conjugate(kiwi, stem):
    # Akar berakhiran ㅅ dan ㄷ (긋다, 묻다, 싣다) sering salah dibentuk oleh generator.
    if (ord(stem[-1]) - 0xAC00) % 28 in (7, 19) or not all("가" <= c <= "힣" for c in stem):
        return None
    compound = stem.endswith("하") and len(stem) > 2
    parts = [(stem[:-1], "NNG"), ("하", "XSV")] if compound else [(stem, "VV")]
    past, modifier, plain = (kiwi.join(parts + [ending] + rest) for ending, rest in
                             ((("었", "EP"), [("다", "EF")]), (("ᆫ", "ETM"), []), (("지", "EC"), [])))
    if compound:
        past = past.replace("하였다", "했다")
    if not plain.endswith("지") or " " in past + modifier + plain:
        return None
    for text in (past, modifier + " 것", plain + " 않았다"):
        found = {(t.form, t.tag.split("-")[0]) for t in kiwi.tokenize(text)}
        if not set(parts) <= found:
            return None
    return past, modifier, plain


# Satu pasangan per kata kerja, kata kerja tersering lebih dahulu, lalu dibagi secara acak.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="folder with train, dev and test parquet files of ko_kaist")
    parser.add_argument("--output", default="configs/final_verbs.json")
    parser.add_argument("--sizes", type=int, nargs=4, default=[400, 50, 50, 300], help="train, validation, calibration, test")
    arguments = parser.parse_args()
    kiwi, folder = Kiwi(), Path(arguments.data)
    pairs = read_pairs(folder)
    used = {e[2] for e in EVENTS} | {e[1] for e in TEST_EVENTS} | {e[1] for e in FRESH_EVENTS}
    counts, best = collections.Counter(), {}
    for (noun, stem), count in sorted(pairs.items()):
        counts[stem] += count
        if count > best.get(stem, ("", 0))[1]:
            best[stem] = noun, count
    events, need, repeated = [], sum(arguments.sizes), 0
    # Pasangan yang muncul lebih dari sekali didahulukan karena lebih wajar.
    for stem, _ in sorted(counts.items(), key=lambda x: (best[x[0]][1] < 2, -x[1], x[0])):
        forms = None if stem in SKIP else conjugate(kiwi, stem)
        # Kata kerja dari uji lama dan bentuk yang sama dari akar lain tidak dipakai lagi.
        if forms and forms[0] not in used:
            used.add(forms[0])
            repeated += best[stem][1] > 1
            events.append([kiwi.join([(best[stem][0], "NNG"), ("를", "JKO")]), *forms])
        if len(events) == need:
            break
    if len(events) < need:
        raise SystemExit(f"only {len(events)} verbs passed, {need} needed")
    # Test memakai bagian awal daftar: pasangan yang berulang di korpus, supaya kalimatnya lebih wajar.
    draw = random.Random(2026)
    first, rest = events[:arguments.sizes[3]], events[arguments.sizes[3]:]
    draw.shuffle(first)
    draw.shuffle(rest)
    events = rest + first
    result, start = {"source": "universal-dependencies/universal_dependencies ko_kaist, CC BY-SA 4.0", "revision": REVISION}, 0
    for split, size in zip(("train", "validation", "calibration", "test"), arguments.sizes):
        result[split], start = events[start:start + size], start + size
    text = json.dumps(result, ensure_ascii=False, indent=0) + "\n"
    Path(arguments.output).write_text(text, encoding="utf-8")
    print(len(pairs), "pairs;", len(counts), "verbs;", len(events), "kept;", repeated, "with a repeated pair;", hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
