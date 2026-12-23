"""Pilot of literal-like versus natural Korean premise rewrites with frozen NLI heads."""
import csv
import json
import hashlib
from pathlib import Path
from random import Random

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from korean_decision.config import ModelConfig
from korean_decision.empirical import CachedHead, build_cache, cached_batch, read_cache
from korean_decision.training import atomic_json, load_checkpoint, predict

ROOT = Path("runs/korean_nli_style_pilot")
VALIDATION = Path("runs/kornli_confidence_validation")
QWEN = Path("runs/screening_gpu/klue/fraction_1/linear/lr_0.001_seed_42/best.pt")
ROBERTA = Path("artifacts/roberta_cache/models--klue--roberta-base/snapshots/02f94ba5e3fcb7e2a58a390b8639b0fac974a8da")
PROMPT = "주어진 전제에 비추어 가설의 관계는 무엇입니까? 가설: "
LABELS = ["entailment", "neutral", "contradiction"]


def topic(word):
    return word + ("은" if (ord(word[-1]) - 0xAC00) % 28 else "는")


def examples():
    items = []
    def add(family, english, literal, natural, entailment, neutral, contradiction):
        item = dict(scenario=f"s{len(items)+1:02}", family=family, english_reference=english,
                    premises=dict(literal=literal, natural=natural),
                    hypotheses=dict(zip(LABELS, (entailment, neutral, contradiction))))
        items.append(item)

    for name, day, other, subject in [
        ("지수","월요일","화요일","국어"), ("민호","화요일","수요일","수학"),
        ("서연","목요일","금요일","과학"), ("현우","금요일","토요일","영어"),
    ]:
        add("submission", f"{name} turned in the assignment on {day}, not {other}.",
            f"과제는 {other}이 아닌 {day}에 {name}에 의해 제출되었다.",
            f"{name} 학생은 과제를 {other}이 아니라 {day}에 냈다.",
            f"{name} 학생은 {day}에 과제를 제출했다.", f"그 과제는 {subject} 과목 과제였다.",
            f"{name} 학생은 {other}에 그 과제를 제출했다.")
    for facility, count, other in [("도서관",3,5),("체육관",4,6),("박물관",7,4),("수영장",6,3)]:
        add("duration", f"The {facility} was closed for exactly {count} days.",
            f"{facility}의 폐쇄는 정확히 {count}일 동안 지속되었다.",
            f"{topic(facility)} 딱 {count}일 동안 문을 닫았다.",
            f"{facility} 폐쇄 기간은 {count}일이었다.", f"{topic(facility)} 정기 점검으로 문을 닫았다.",
            f"{facility} 폐쇄 기간은 {other}일이었다.")
    for name, office, task in [
        ("수민","안내실","방문자 명단"), ("정우","자료실","문서 목록"),
        ("유진","행정실","신청서"), ("다은","관리실","점검표"),
    ]:
        add("exclusive_permission", f"Only {name} was allowed to enter the {office}.",
            f"{office}에 들어가는 것이 허용된 사람은 {name} 한 명뿐이었다.",
            f"{office}에는 {name} 씨만 들어갈 수 있었다.",
            f"{name} 씨는 {office} 출입 허가를 받았다.", f"{name} 씨는 {task} 확인 업무를 맡았다.",
            f"{name} 씨 외에도 {office}에 들어갈 수 있는 사람이 있었다.")
    for team, item, count, other in [
        ("준비팀","상자",8,6), ("운영팀","봉투",12,10),
        ("지원팀","수첩",15,18), ("기록팀","배지",20,30),
    ]:
        add("inventory", f"The {team} received exactly {count} units of {item}.",
            f"정확히 {count}개의 {item}가 {team}에 의해 수령되었다." if item in {"상자","배지"} else
            f"정확히 {count}개의 {item}이 {team}에 의해 수령되었다.",
            f"{team}은 {item}{chr(0xC744) if (ord(item[-1])-0xAC00)%28 else chr(0xB97C)} 딱 {count}개 받았다.",
            f"{team}이 받은 {item} 수는 {count}개였다.", f"받은 {topic(item)} 모두 같은 색이었다.",
            f"{team}이 받은 {item} 수는 {other}개였다.")
    for task, hour, other in [("회의",9,10),("수업",10,11),("공연",11,12),("검사",8,9)]:
        add("start_time", f"The {task} started at {hour}:00, not {other}:00.",
            f"{task}의 시작이 {other}시가 아닌 {hour}시에 이루어졌다.",
            f"{task}는 {other}시가 아니라 {hour}시에 시작했다." if task in {"회의","검사"} else
            f"{task}은 {other}시가 아니라 {hour}시에 시작했다.",
            f"{task} 시작 시각은 {hour}시였다.", f"{task}에는 스무 명이 참석했다.",
            f"{task} 시작 시각은 {other}시였다.")
    for name, place, other in [
        ("하늘","서울","부산"), ("예진","대전","광주"),
        ("서준","수원","인천"), ("윤아","춘천","전주"),
    ]:
        add("residence", f"Last year, {name} lived only in {place}, never in {other}.",
            f"작년 {name}의 거주지는 {place}로 한정되었고 {other}에서의 거주 사실은 없었다.",
            f"{name} 씨는 작년에 {place}에서만 살았고 {other}에서는 살지 않았다.",
            f"{name} 씨는 작년에 {place}에서 살았다.", f"{name} 씨는 작년에 혼자 살았다.",
            f"{name} 씨는 작년에 {other}에서 살았다.")
    return items


def prepare():
    items = examples()
    atomic_json(ROOT / "draft_items.json", items)
    partitions = {"calibration": [], "test": []}
    review = []
    review_key = []
    rng = Random(42)
    for i, item in enumerate(items):
        for label, relation in enumerate(LABELS):
            hypothesis = item["hypotheses"][relation]
            pair = f"{item['scenario']}-{relation}"
            for style, text in item["premises"].items():
                # Both rewrites and all hypotheses for a scenario stay in the same cache partition.
                # Both partitions are used for this exploratory audit; no calibrator is fitted.
                split = "calibration" if i % 4 == 0 else "test"
                partitions[split].append(dict(
                    id=pair + "-" + style, group_id=item["scenario"], pair_id=pair,
                    source="synthetic-style-pilot", split=split, state=text, question=PROMPT + hypothesis,
                    options=["함의", "중립", "모순"], target=label,
                    style=style, family=item["family"], review_status="pending_native_review"))
            order = sorted(item["premises"])
            rng.shuffle(order)
            blind_id = f"R{len(review)+1:03}"
            review_key.append(dict(pair_id=blind_id, source_pair=pair, style_a=order[0], style_b=order[1], expected_label=relation))
            review.append(dict(pair_id=blind_id, reference=item["english_reference"],
                               premise_a=item["premises"][order[0]], premise_b=item["premises"][order[1]],
                               hypothesis=hypothesis, meaning_equivalent="", same_nli_label="",
                               label_a="", label_b="", more_natural="", notes=""))
    atomic_json(ROOT / "review_key.json", review_key)
    with (ROOT / "native_review_template.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(review[0]))
        writer.writeheader()
        writer.writerows(review)
    return partitions


def qwen_scores(parts):
    key = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]
    path = ROOT / ("qwen_cache_" + key)
    build_cache(path, parts, device="cuda", batch_size=8)
    index, cache, weights = read_cache(path, parts)
    saved = load_checkpoint(QWEN)
    assert torch.equal(weights, saved["model"]["answer_weights"])
    model = CachedHead(ModelConfig(**index["model_config"]), weights, "linear")
    model.load_state_dict(saved["model"], strict=True)
    model.to("cuda").eval()
    def batch(rows):
        return cached_batch(rows, cache, len(weights))
    return predict(model, [r for rows in parts.values() for r in rows], batch, device="cuda", batch_size=16)


def roberta_scores(rows):
    tokenizer = AutoTokenizer.from_pretrained(ROBERTA)
    encoder = AutoModel.from_pretrained(ROBERTA, add_pooling_layer=False, use_safetensors=True).to("cuda").eval()
    state = torch.load(VALIDATION / "roberta_head.pt", weights_only=True, map_location="cpu")
    classifier = torch.nn.Linear(len(state["center"]), 3)
    classifier.load_state_dict(state["head"], strict=True)
    classifier.eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            batch = rows[start:start+32]
            tokens = tokenizer([r["state"] for r in batch],
                               [r["question"].removeprefix(PROMPT) for r in batch],
                               padding=True, return_tensors="pt", return_token_type_ids=False).to("cuda")
            features = encoder(**tokens).last_hidden_state[:, 0].cpu()
            logits = classifier((features - state["center"]) / state["scale"]).tolist()
            result.extend(dict(id=r["id"], logits=z) for r,z in zip(batch, logits))
    return result


def summarize(rows, scores, temperature, threshold):
    by_id = {r["id"]: r for r in rows}
    assert len(scores) == len(by_id) and {s["id"] for s in scores} == set(by_id)
    model_out = {}
    for row in scores:
        original = by_id[row["id"]]
        conf, label = torch.tensor(row["logits"], dtype=torch.float64).div(temperature).softmax(-1).max(-1)
        model_out[row["id"]] = dict(original, confidence=float(conf), prediction=int(label),
                                   correct=int(label) == original["target"], accepted=float(conf) >= threshold)
    bases = [x for x in model_out.values() if x["style"] == "literal"]
    paired = [(model_out[x["pair_id"]+"-literal"], model_out[x["pair_id"]+"-natural"]) for x in bases]
    result = {}
    for style, i in [("literal",0), ("natural",1)]:
        examples = [p[i] for p in paired]
        covered = [x for x in examples if x["accepted"]]
        result[style] = dict(n=len(examples), accuracy=np.mean([x["correct"] for x in examples]),
                             coverage=len(covered)/len(examples), answered_accuracy=(np.mean([x["correct"] for x in covered]) if covered else None),
                             accepted_errors=sum(not x["correct"] for x in covered))
    result["prediction_flips"] = sum(a["prediction"] != b["prediction"] for a,b in paired)
    result["abstention_flips"] = sum(a["accepted"] != b["accepted"] for a,b in paired)
    def effect_by_cluster(key):
        clusters = {}
        for a,b in paired:
            clusters.setdefault(a["group_id"], []).append(int(b[key])-int(a[key]))
        vals = np.array([np.mean(xs) for xs in clusters.values()])
        rng = np.random.default_rng(42)
        draws = rng.choice(vals, size=(5000,len(vals))).mean(axis=1)*100
        return dict(delta_pp=float(vals.mean()*100), descriptive_ci95_pp=np.quantile(draws,[0.025,0.975]).tolist())
    result["natural_minus_literal"] = {key:effect_by_cluster(key) for key in ("correct","accepted")}
    return result, list(model_out.values())


def main():
    torch.set_num_threads(4)
    parts = prepare()
    rows = [r for split in parts.values() for r in split]
    params = json.loads((VALIDATION / "results.json").read_text(encoding="utf-8"))
    results = dict(scope="exploratory synthetic draft; independent native review pending; no recalibration on these records",
                   scenarios=24, paired_examples=72, families=6)
    for name, scores in [("qwen", qwen_scores(parts)), ("roberta", roberta_scores(rows))]:
        result, predictions = summarize(rows, scores, params[name]["source_temperature"], params[name]["source_threshold"])
        results[name] = result
        atomic_json(ROOT / f"{name}_predictions.json", predictions)
    atomic_json(ROOT / "results.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
