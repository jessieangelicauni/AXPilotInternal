"""No-training stop test: do models misread Korean double negation more than matched sentences?"""

import torch

# Subjek (berakhir vokal), pelengkap, bentuk lampau, bentuk adnominal, dan akar sebelum "않다".
EVENTS = [tuple(line.split("|")) for line in """
민수|회의에|참석했다|참석한|참석하지
지우|보고서를|제출했다|제출한|제출하지
현서|계약서에|서명했다|서명한|서명하지
서아|약을|먹었다|먹은|먹지
은서|문을|잠갔다|잠근|잠그지
태호|서울로|이사했다|이사한|이사하지
수지|시험에|합격했다|합격한|합격하지
영재네 회사|신제품을|출시했다|출시한|출시하지
정부|예산안을|승인했다|승인한|승인하지
연구소|실험 결과를|공개했다|공개한|공개하지
학교|행사를|취소했다|취소한|취소하지
미주|책을|반납했다|반납한|반납하지
준서|친구에게|사과했다|사과한|사과하지
유나|예약을|변경했다|변경한|변경하지
진우|면접을|보았다|본|보지
세라|대출을|받았다|받은|받지
동혁의 누나|차를|팔았다|판|팔지
보라|편지를|보냈다|보낸|보내지
민지|돈을|갚았다|갚은|갚지
구청 담당자|서류를|확인했다|확인한|확인하지
변호사|증거를|제시했다|제시한|제시하지
의사|수술을|권했다|권한|권하지
배우|출연을|거절했다|거절한|거절하지
영화감독 이모부|대본을|수정했다|수정한|수정하지
기자|사실을|보도했다|보도한|보도하지
우리 회사|직원을|채용했다|채용한|채용하지
협회|규정을|바꾸었다|바꾼|바꾸지
재희|비밀번호를|잊었다|잊은|잊지
소라|여권을|잃어버렸다|잃어버린|잃어버리지
윤서|열차를|놓쳤다|놓친|놓치지
경수|담배를|끊었다|끊은|끊지
혜리|수업에|늦었다|늦은|늦지
승호|병원에|갔다|간|가지
나미|집에|돌아왔다|돌아온|돌아오지
도서관 사서|자료를|찾았다|찾은|찾지
경비원 아저씨|불을|껐다|끈|끄지
이웃 할머니|창문을|닫았다|닫은|닫지
운전기사|신호를|지켰다|지킨|지키지
판매자|환불을|약속했다|약속한|약속하지
시청 관계자|잘못을|인정했다|인정한|인정하지
요리사|소금을|넣었다|넣은|넣지
선수 대표|제안을|받아들였다|받아들인|받아들이지
조카|숙제를|끝냈다|끝낸|끝내지
간호사|환자를|깨웠다|깨운|깨우지
은주|세금을|냈다|낸|내지
상우|회사를|그만두었다|그만둔|그만두지
이모|김치를|만들었다|만든|만들지
수리 기사|부품을|교체했다|교체한|교체하지
""".strip().splitlines()]

# Setiap bentuk: templat, jumlah negasi, dan perannya dalam aturan.
FORMS = {
    "plain": ("{s}는 {o} {past}.", 0, "report"),
    "single": ("{s}는 {o} {ji} 않았다.", 1, "report"),
    "affirm_fact": ("{s}가 {o} {adn} 것은 사실이다.", 0, "matched"),
    "affirm_claim": ("{s}가 {o} {past}는 말은 사실이다.", 0, "matched"),
    "single_outer_cleft": ("{s}가 {o} {adn} 것은 아니다.", 1, "single"),
    "single_outer_claim": ("{s}가 {o} {past}는 말은 사실이 아니다.", 1, "single"),
    "single_inner_fact": ("{s}가 {o} {ji} 않은 것은 사실이다.", 1, "single"),
    "double_cleft": ("{s}가 {o} {ji} 않은 것은 아니다.", 2, "double"),
    "double_claim": ("{s}가 {o} {ji} 않았다는 말은 사실이 아니다.", 2, "double"),
}


# Menyusun kalimat dari satu peristiwa; kebenaran ditentukan oleh paritas negasi.
def sentence(event, form):
    names = dict(zip(("s", "o", "past", "adn", "ji"), event))
    return FORMS[form][0].format(**names)


# Membuat dua format soal, masing-masing dengan kedua urutan pilihan.
def questions(event, form):
    """Return [(format, state, question, options, gold)] for one event and form."""
    happened = FORMS[form][1] % 2 == 0
    state = sentence(event, form)
    subject, thing, past = event[:3]
    result = []
    for name, question, options in (
        ("statement", "글의 내용과 일치하는 문장은 무엇입니까?", [sentence(event, "plain"), sentence(event, "single")]),
        ("yes_no", f"글에 따르면 {subject}는 {thing} {past[:-1]}습니까?", ["예", "아니요"]),
    ):
        gold = 0 if happened else 1
        result.append((name, state, question, options, gold))
        result.append((name, state, question, options[::-1], 1 - gold))
    return result


# Merata-ratakan margin kedua urutan sehingga kesukaan pada huruf A atau B saling meniadakan.
def margins(rows):
    result = {}
    for row in rows:
        gold = row["gold"]
        key = row["event"], row["form"], row["format"]
        result[key] = result.get(key, 0.0) + (row["logits"][gold] - row["logits"][1 - gold]) / 2
    return result


# Menerapkan aturan yang di-commit; model yang gagal pada kalimat kontrol tidak dinilai.
def judge(records, config):
    import numpy

    generator = numpy.random.default_rng(config["bootstrap_seed"])
    picks = generator.integers(0, len(EVENTS), (config["bootstrap_draws"], len(EVENTS)))
    formats, models = ("statement", "yes_no"), {}
    for model in config["models"]:
        table = margins([r for r in records if r["model"] == model])
        correct = {(f, k): numpy.array([float(table[n, f, k] > 0) for n in range(len(EVENTS))])
                   for f in FORMS for k in formats}

        # Akurasi per peristiwa untuk satu peran, dirata-ratakan atas bentuk dan format.
        def group(role, kinds=formats):
            return numpy.mean([correct[f, k] for f in FORMS if FORMS[f][2] == role for k in kinds], axis=0)

        gate = (group("matched").mean() + group("single").mean()) / 2
        gap = group("matched") - group("double")
        models[model] = dict(
            control_accuracy=float(gate), matched=float(group("matched").mean()), single=float(group("single").mean()),
            double=float(group("double").mean()), gap=float(gap.mean()),
            gap_interval95=[float(x) for x in numpy.percentile(gap[picks].mean(1), [2.5, 97.5])],
            gap_by_format={k: float((group("matched", (k,)) - group("double", (k,))).mean()) for k in formats},
            informative=bool(gate >= config["minimum_control_accuracy"]),
            forms={f"{f}/{k}": float(v.mean()) for (f, k), v in correct.items()})
    informative = [m for m in models.values() if m["informative"]]
    holds = [m["gap"] >= config["minimum_gap"] and m["gap_interval95"][0] > 0
             and all(v > 0 for v in m["gap_by_format"].values()) for m in informative]
    decision = "inconclusive" if not informative else "continue" if all(holds) else "stop"
    return dict(decision=decision, models=models)
