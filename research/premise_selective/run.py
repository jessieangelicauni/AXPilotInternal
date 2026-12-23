"""Test premise interventions as confidence features for frozen Korean NLI."""
import hashlib
import json
import runpy
import time
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from korean_decision.data import make_klue_rows
from korean_decision.evaluation import fit_temperature
from korean_decision.prompts import tokenize_choices
from korean_decision.qwen import load_qwen3
from korean_decision.training import atomic_json, load_checkpoint

ROOT = Path("runs/premise_selective")
PREVIOUS = Path("runs/kornli_confidence_validation")
ROBERTA = Path("artifacts/roberta_cache/models--klue--roberta-base/snapshots/02f94ba5e3fcb7e2a58a390b8639b0fac974a8da")
QWEN = Path("runs/screening_gpu/klue/fraction_1/linear/lr_0.001_seed_42/best.pt")
LEAP_REVISION = "fbaf8b20ecad94de5970db3cc50b411da276694b"
PROMPT = "주어진 전제에 비추어 가설의 관계는 무엇입니까? 가설: "
LABELS = {"entailment": 0, "neutral": 1, "contradiction": 2}
METHODS = ("max_probability", "temperature", "margin", "logits", "logits_plus_null", "logits_plus_replacement", "logits_plus_both")
VIEWS = ("null_premise", "replacement_premise")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def leap_rows(split):
    raw = json.loads((ROOT / f"leap_{split}.json").read_text(encoding="utf-8-sig"))
    rows = make_klue_rows(
        [dict(premise=r["sentence1"], hypothesis=r["sentence2"], label=LABELS[r["gold_label"].lower()],
              guid="leap-" + r["guid"]) for r in raw],
        dict(folder="leap", revision=LEAP_REVISION, license="see upstream repository", repo="onspark/LEAP_NLI_v2.0"),
        split,
    )
    for row, original in zip(rows, raw):
        row["group_id"] = original["guid"].split("_")[0]
    return rows


def replace_with_length_matched(rows, bank, key):
    ordered = sorted({r["state"] for r in bank}, key=lambda text: (len(text), text))
    lengths = [len(x) for x in ordered]
    if len(ordered) < 2:
        raise ValueError("A premise bank needs more than one distinct text")
    result = []
    for row in rows:
        length = len(row["state"])
        position = bisect_left(lengths, length)
        choices = [text for text in ordered[max(0, position-25):position+25]
                   if text != row["state"]]
        # Among nearby lengths, use a fixed ID hash to avoid using outcomes in premise selection.
        index = int(hashlib.sha256(f"{key}/{row['id']}".encode()).hexdigest()[:12], 16)
        result.append(choices[index % len(choices)])
    return result


def prepare(tokenizer):
    previous = runpy.run_path(str(Path(__file__).resolve().parents[1] / "kornli_confidence" / "validate.py"))
    train, data = previous["prepare"]()
    leap_test = leap_rows("test")
    leap_dev = leap_rows("dev")
    test_groups = {r["group_id"] for r in leap_test}
    test_premises = {previous["normalize"](r["state"]) for r in leap_test}
    leap_bank = [r for r in leap_dev if r["group_id"] not in test_groups and
                 previous["normalize"](r["state"]) not in test_premises]
    # Keep intact input pairs within the shared RoBERTa length limit.
    lengths = tokenizer([r["state"] for r in leap_test], [r["question"].removeprefix(PROMPT) for r in leap_test],
                        truncation=False, verbose=False, return_length=True)["length"]
    legal = [r for r, size in zip(leap_test, lengths) if size <= 400]
    if len(legal) < 200:
        raise ValueError(f"Too few intact LEAP examples: {len(legal)}")
    # Only corpus with a known group identifier is used for this domain's premise replacements.
    bank_lengths = tokenizer([r["state"] for r in leap_bank], truncation=False, verbose=False, return_length=True)["length"]
    leap_bank = [r for r,n in zip(leap_bank,bank_lengths) if n <= 350]
    splits = dict(source_calibration=data["klue"]["calibration"],
                  source_test=data["klue"]["test"], kornli_test=data["kornli"]["test"], leap_test=legal)
    replacements = {
        key: replace_with_length_matched(rows, leap_bank if key == "leap_test" else train, key)
        for key, rows in splits.items()
    }
    plan = dict(
        scope="Method frozen before intervention scores. KLUE and KorNLI previously used for confidence-transfer work; LEAP external.",
        primary="LEAP accuracy at 50 percent matched coverage, logistic model with both premise views minus logistic model with original logits only",
        decision_rule="Continue toward method paper only if gain is at least 5 pp and cluster-bootstrap lower bound positive for both backbones",
        secondary="KorNLI and KLUE diagnostics, margin and temperature baselines, single-view controls, fixed source thresholds",
        fit="600 source labels, no target labels for any fitted comparator; frozen NLI class predictions",
        regularizer="0.01 L2; fixed LBFGS optimizer; fit only on source calibration",
        intervention="omit premise with a fixed placeholder; replace with a different approximately length-matched premise; no gold labels assigned to edited inputs",
        leap_revision=LEAP_REVISION, leap_filter_max_roberta_pair_tokens=400,
        leap_dev_sha256=digest(ROOT / "leap_dev.json"), leap_test_sha256=digest(ROOT / "leap_test.json"),
        excluded_leap_test=len(leap_test)-len(legal), leap_bank_n=len(leap_bank),
        leap_groups=len({r["group_id"] for r in legal}),
        composition={key:dict(Counter(str(r["target"]) for r in rows)) for key,rows in splits.items()},
        data_ids={key:[r["id"] for r in rows] for key,rows in splits.items()},
        qwen_checkpoint_sha256=digest(QWEN), roberta_head_sha256=digest(PREVIOUS / "roberta_head.pt"),
    )
    plan_path = ROOT / "protocol.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise ValueError("Saved protocol differs")
    atomic_json(plan_path, plan)
    print("Frozen protocol", {key:len(rows) for key,rows in splits.items()}, "LEAP groups", plan["leap_groups"], flush=True)
    return splits, replacements


def qwen_scorer():
    encoder, tokenizer = load_qwen3(local_files_only=True, max_length=4096, load_dtype="float32",
                                   gradient_checkpointing=False)
    encoder.to("cuda").eval()
    state = load_checkpoint(QWEN)["model"]
    weight, bias = state["head.classifier.weight"].cuda(), state["head.classifier.bias"].cuda()
    def score(rows, premises):
        logits = []
        with torch.inference_mode():
            for start in range(0,len(rows),8):
                selected = rows[start:start+8]
                batch = tokenize_choices(tokenizer, premises[start:start+8],
                                         [r["question"] for r in selected],
                                         [r["options"] for r in selected],
                                         max_length=4096, device="cuda")
                mask = batch["attention_mask"]
                hidden = encoder(batch["input_ids"], mask)
                positions = torch.arange(mask.shape[1], device="cuda").expand_as(mask)
                last = positions.masked_fill(~mask, -1).max(-1).values
                pooled = hidden[torch.arange(len(selected), device="cuda"), last]
                logits.extend(torch.nn.functional.linear(pooled.float(), weight, bias).cpu().tolist())
        return logits
    return score


def roberta_scorer(tokenizer):
    encoder = AutoModel.from_pretrained(ROBERTA, add_pooling_layer=False, use_safetensors=True).to("cuda").eval()
    state = torch.load(PREVIOUS / "roberta_head.pt", map_location="cpu", weights_only=True)
    center, scale = state["center"].cuda(), state["scale"].cuda()
    weight, bias = state["head"]["weight"].cuda(), state["head"]["bias"].cuda()
    def score(rows, premises):
        logits = []
        with torch.inference_mode():
            for start in range(0,len(rows),16):
                selected = rows[start:start+16]
                tokens = tokenizer(premises[start:start+16],
                                   [r["question"].removeprefix(PROMPT) for r in selected],
                                   return_token_type_ids=False, padding=True, truncation=True,
                                   max_length=512, return_tensors="pt").to("cuda")
                hidden = (encoder(**tokens).last_hidden_state[:,0] - center) / scale
                logits.extend(torch.nn.functional.linear(hidden, weight, bias).cpu().tolist())
        return logits
    return score


def collect(model, scorer, splits, replacements):
    prior = json.loads((PREVIOUS / f"{model}_predictions.json").read_text(encoding="utf-8"))
    dataset_names = {"source_calibration":"klue_calibration", "source_test":"klue_test", "kornli_test":"kornli_test"}
    result = {}
    for key,rows in splits.items():
        path = ROOT / f"{model}_{key}_scores.json"
        if path.exists():
            artifact = json.loads(path.read_text(encoding="utf-8"))
            if artifact["ids"] != [r["id"] for r in rows]:
                raise ValueError("Score IDs changed")
            result[key] = artifact
            continue
        start = time.perf_counter()
        if key in dataset_names:
            reuse = prior[dataset_names[key]]
            if [r["id"] for r in reuse] != [r["id"] for r in rows]:
                raise ValueError("Reused predictions and evaluation rows differ")
            full = [r["logits"] for r in reuse]
            full_seconds = None
        else:
            full = scorer(rows,[r["state"] for r in rows])
            full_seconds = time.perf_counter()-start
        start = time.perf_counter()
        null = scorer(rows,["제시된 전제가 없습니다."]*len(rows) if model == "qwen" else [""]*len(rows))
        null_seconds = time.perf_counter()-start
        start = time.perf_counter()
        replacement = scorer(rows,replacements[key])
        replacement_seconds = time.perf_counter()-start
        artifact = dict(ids=[r["id"] for r in rows], full=full, null_premise=null,
                        replacement_premise=replacement, seconds=dict(full=full_seconds,
                        null_premise=null_seconds,replacement_premise=replacement_seconds))
        atomic_json(path,artifact)
        result[key] = artifact
        print(model,key,artifact["seconds"],flush=True)
    return result


def log_probs(array):
    values = torch.tensor(array,dtype=torch.float64)
    return values.log_softmax(-1).numpy()


def base_and_views(artifact, rows):
    full = log_probs(artifact["full"])
    prediction = full.argmax(axis=1)
    probs = np.exp(full)
    order = np.sort(probs,axis=1)
    base = np.column_stack([full, order[:,-1], order[:,-1]-order[:,-2], np.eye(3)[prediction],
                            np.log1p([len(r["state"]) for r in rows]),
                            np.log1p([len(r["question"]) for r in rows])])
    views = {}
    for name in VIEWS:
        edited = log_probs(artifact[name])
        base_choice_in_edit = edited[np.arange(len(edited)),prediction]
        shift = full[np.arange(len(full)),prediction]-base_choice_in_edit
        views[name] = np.column_stack([edited,shift,prediction==edited.argmax(axis=1)])
    return base,views,prediction,order


def learner(train, outcomes):
    m = train.mean(axis=0)
    s = train.std(axis=0).clip(0.01)
    x = torch.tensor((train-m)/s,dtype=torch.float64)
    y = torch.tensor(outcomes,dtype=torch.float64)
    layer = torch.nn.Linear(x.shape[1],1,dtype=torch.float64)
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()
    opt = torch.optim.LBFGS(layer.parameters(),max_iter=100,line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(layer(x).ravel(),y)
        loss = loss + 0.005*layer.weight.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    def score(features):
        with torch.no_grad():
            standardized = torch.tensor((features-m)/s,dtype=torch.float64)
            return layer(standardized).ravel().numpy()
    return score


def top_accuracy(score, correct, portion=0.5):
    n = int(len(correct)*portion)
    order = np.argsort(-score,kind="stable")[:n]
    return float(correct[order].mean())


def summary(scores, correct, calibrators):
    results = {}
    for method, score in scores.items():
        keep = score >= calibrators[method]
        order = np.argsort(-score,kind="stable")
        risk = 1 - np.cumsum(correct[order]) / np.arange(1,len(correct)+1)
        results[method] = dict(accuracy_at_50=top_accuracy(score,correct),
                               accuracy_at_25=top_accuracy(score,correct,0.25),
                               accuracy_at_75=top_accuracy(score,correct,0.75),
                               aurc=float(risk.mean()), fixed_threshold_coverage=float(keep.mean()),
                               fixed_threshold_accuracy=float(correct[keep].mean()) if keep.any() else None)
    return results


def cluster_bootstrap(score_a,score_b,correct,groups):
    indices = defaultdict(list)
    for i, group in enumerate(groups):
        indices[group].append(i)
    groups = tuple(np.array(v) for v in indices.values())
    rng = np.random.default_rng(2601)
    values = []
    for _ in range(5000):
        ix = np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
        values.append(100*(top_accuracy(score_a[ix],correct[ix])-top_accuracy(score_b[ix],correct[ix])))
    return np.quantile(values,[0.025,0.975]).tolist()


def evaluate(splits, artifacts):
    model_inputs = {key:base_and_views(artifacts[key],rows) for key,rows in splits.items()}
    def features(key):
        base,views,_,_ = model_inputs[key]
        return dict(logits=base,
                    logits_plus_null=np.column_stack([base,views["null_premise"]]),
                    logits_plus_replacement=np.column_stack([base,views["replacement_premise"]]),
                    logits_plus_both=np.column_stack([base,views["null_premise"],views["replacement_premise"]]))
    source = "source_calibration"
    y = [r["target"] for r in splits[source]]
    source_correct = model_inputs[source][2] == y
    trained = {name:learner(x,source_correct) for name,x in features(source).items()}
    t = fit_temperature(artifacts[source]["full"],y)
    def scores_for(key):
        *_,order = model_inputs[key]
        probs = torch.tensor(artifacts[key]["full"],dtype=torch.float64).div(t).softmax(-1).numpy()
        return dict(max_probability=order[:,-1], temperature=probs.max(axis=1),margin=order[:,-1]-order[:,-2],
                    **{name:trained[name](x) for name,x in features(key).items()})
    cutoffs = {k:float(np.sort(v)[len(v)//2]) for k,v in scores_for(source).items()}
    output = {}
    for key,rows in splits.items():
        if key == source:
            continue
        correct = model_inputs[key][2] == [r["target"] for r in rows]
        scores = scores_for(key)
        measures = summary(scores,correct,cutoffs)
        output[key] = dict(
            n=len(rows), all_answered_accuracy=float(correct.mean()), scores=measures,
            paired_gain_vs_logit_probe_pp=100*(measures["logits_plus_both"]["accuracy_at_50"]-measures["logits"]["accuracy_at_50"]),
            exploratory_cluster_ci95_pp=cluster_bootstrap(scores["logits_plus_both"],scores["logits"],correct,
                                                        [r["group_id"] for r in rows]),
        )
    return output


def main():
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(ROBERTA)
    splits,replacements = prepare(tokenizer)
    results = {}
    for model in ("roberta","qwen"):
        factory = (lambda: roberta_scorer(tokenizer)) if model == "roberta" else qwen_scorer
        scorer = factory()
        artifacts = collect(model,scorer,splits,replacements)
        del scorer
        torch.cuda.empty_cache()
        results[model] = evaluate(splits,artifacts)
        atomic_json(ROOT / "results.json",results)
        print(model,{key:(round(r["paired_gain_vs_logit_probe_pp"],2),r["exploratory_cluster_ci95_pp"])
                     for key,r in results[model].items()},flush=True)


if __name__ == "__main__":
    main()
