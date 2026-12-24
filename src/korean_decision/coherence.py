"""No-training stop test: coherent projection of linked answers against equal-cost paraphrasing."""

import torch
from torch.nn import functional as F
from .prompts import get_label_ids, make_prompt
from .split_test import TOPICS, make_item

YES_NO = ["아니요", "예"]
GROUPS = (("정치", "경제", "사회"), ("IT과학", "생활문화"), ("세계", "스포츠"))


def linked_questions(task, row):
    """Return (state, original, paraphrases, linked).

    Each question is (text, options, relation); relation[y] is the option that must be
    chosen when the original answer is y. A paraphrase has the identity relation.
    """
    # Relasi ditulis tangan dan benar menurut definisi, bukan dipelajari.
    state, question, options, _ = make_item(task, row)
    same = list(range(len(options)))
    if task == "ynat":
        texts = ["이 제목의 기사는 어느 분야에 속합니까?", "다음 중 이 기사 제목에 가장 알맞은 주제를 고르세요.",
                 "이 뉴스 제목은 어떤 주제를 다룹니까?"]
        linked = [(f"이 기사 제목의 주제는 {', '.join(g)} 중 하나입니까?", YES_NO, [int(t in g) for t in TOPICS])
                  for g in GROUPS]
    elif task == "nli":
        claim = row["hypothesis"]
        texts = ["앞의 글에 따르면 다음 문장은 맞습니까? " + claim, "글의 내용으로 볼 때 이 문장은 어떻습니까? " + claim,
                 "다음 진술의 참과 거짓을 판단하세요. " + claim]
        linked = [("다음 문장은 확실히 참입니까? " + claim, YES_NO, [1, 0, 0]),
                  ("다음 문장은 글만으로는 참인지 거짓인지 알 수 없습니까? " + claim, YES_NO, [0, 1, 0]),
                  ("다음 문장은 확실히 거짓입니까? " + claim, YES_NO, [0, 0, 1])]
    elif task == "boolq":
        texts = ["글을 읽고 다음 질문에 답하세요. " + question]
        linked = [("다음 질문의 올바른 답은 '아니요'입니까? " + question, YES_NO, [1, 0])]
    elif task == "wic":
        texts = [f"'{row['word']}'은(는) 두 문장에서 같은 뜻으로 쓰였습니까?"]
        linked = [(f"두 문장에서 '{row['word']}'의 의미가 서로 다릅니까?", YES_NO, [1, 0])]
    elif task == "copa":
        texts = [f"다음 중 이 문장의 {row['question']}(으)로 더 알맞은 것은 무엇입니까?"]
        linked = [(f"다음 중 이 문장의 {row['question']}(으)로 덜 알맞은 것은 무엇입니까?", options, [1, 0])]
    else:
        raise ValueError("unknown task")
    return state, (question, options, same), [(t, options, same) for t in texts], linked


# Membaca semua pertanyaan satu contoh dalam satu batch, satu forward, tanpa generate().
@torch.no_grad()
def ask(model, tokenizer, state, questions, max_tokens=None):
    rows = [tokenizer(make_prompt(state, text, options), add_special_tokens=False)["input_ids"]
            for text, options, _ in questions]
    if max_tokens is not None and max(map(len, rows)) > max_tokens:
        return None
    width, device = max(map(len, rows)), next(model.parameters()).device
    ids = torch.zeros(len(rows), width, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for n, row in enumerate(rows):
        ids[n, : len(row)] = torch.tensor(row, device=device)
        mask[n, : len(row)] = 1
    hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    last = hidden[torch.arange(len(rows), device=device), mask.sum(1) - 1].float()
    letters = model.get_input_embeddings().weight[get_label_ids(tokenizer)].float()
    scores = (last @ letters.T).cpu()
    return [scores[n, : len(q[1])].tolist() for n, q in enumerate(questions)]


# Mencocokkan temperature dan, bila diminta, bias jawaban pada fold kalibrasi saja.
def fit_calibration(logits, labels, penalty, bias=True):
    logits, labels = torch.as_tensor(logits, dtype=torch.float64), torch.as_tensor(labels)
    scale = torch.zeros((), dtype=torch.float64, requires_grad=True)
    shift = torch.zeros(logits.shape[1], dtype=torch.float64, requires_grad=bias)
    optimizer = torch.optim.LBFGS([scale, shift] if bias else [scale], max_iter=200, line_search_fn="strong_wolfe")

    # Penalti kecil menjaga solusi tetap terbatas ketika sinyalnya lemah.
    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits * scale.exp() + shift, labels) + penalty * (shift.square().sum() + scale.square())
        loss.backward()
        return loss

    optimizer.step(closure)
    return scale.detach().exp(), shift.detach()


def project(answers, relations):
    """Project independent answer distributions onto the coherent set.

    The joint q(a1..aK) = prod_j q_j(a_j) is projected (minimum KL(p || q)) onto distributions
    supported on answer tuples that some class y generates. The result is
    p(y) proportional to prod_j q_j(relation_j[y]); returned as unnormalised log scores.
    """
    # Bentuk tertutup ini tidak memerlukan solver atau iterasi.
    return sum(torch.as_tensor(a, dtype=torch.float64).log_softmax(-1)[:, relation]
               for a, relation in zip(answers, relations))


# Menghitung log loss held-out per contoh untuk setiap arm dengan kalibrasi yang setara.
def arm_losses(rows, folds, penalty):
    labels = torch.tensor([r["label"] for r in rows])
    classes = len(rows[0]["relations"]["single"][0])
    result = {arm: torch.zeros(len(rows), dtype=torch.float64) for arm in ("single", "paraphrase", "coherent", "wrong", "prior")}
    correct = {arm: torch.zeros(len(rows)) for arm in result}
    fold = torch.arange(len(rows)) % folds
    for held in range(folds):
        fit, test = fold != held, fold == held

        # Mengalibrasi satu pertanyaan dengan label turunannya sendiri.
        def calibrated(kind, number):
            logits = torch.tensor([r["logits"][kind][number] for r in rows], dtype=torch.float64)
            relation = torch.tensor(rows[0]["relations"][kind][number])
            scale, shift = fit_calibration(logits[fit], relation[labels[fit]], penalty)
            return (logits * scale + shift).log_softmax(-1), relation.tolist()

        original = calibrated("single", 0)
        extra = {k: [calibrated(k, n) for n in range(len(rows[0]["logits"][k]))] for k in ("paraphrase", "linked")}
        shifted = [(a, r[1:] + r[:1]) for a, r in extra["linked"]]
        for arm, parts in (("single", [original]), ("paraphrase", [original, *extra["paraphrase"]]),
                           ("coherent", [original, *extra["linked"]]), ("wrong", [original, *shifted])):
            scores = project([a for a, _ in parts], [r for _, r in parts])
            scale, _ = fit_calibration(scores[fit], labels[fit], penalty, bias=False)
            result[arm][test] = F.cross_entropy(scores[test] * scale, labels[test], reduction="none")
            correct[arm][test] = (scores[test].argmax(-1) == labels[test]).float()
        prior = (torch.bincount(labels[fit], minlength=classes) + 1.0).double().log().expand(len(rows), -1)
        result["prior"][test] = F.cross_entropy(prior[test], labels[test], reduction="none")
        correct["prior"][test] = (prior[test].argmax(-1) == labels[test]).float()
    return {k: v.numpy() for k, v in result.items()}, {k: float(v.mean()) for k, v in correct.items()}


# Menerapkan aturan yang sudah di-commit pada kedua model.
def judge(records, config):
    import numpy

    losses, accuracy = {}, {}
    for model in config["models"]:
        for task in config["tasks"]:
            rows = [r for r in records if r["model"] == model and r["task"] == task]
            losses[model, task], accuracy[f"{model}/{task}"] = arm_losses(rows, config["folds"], config["bias_penalty"])
    generator = numpy.random.default_rng(config["bootstrap_seed"])
    count = config["items_per_task"]
    # Contoh yang sama dipakai kedua model, jadi indeks bootstrap juga dipakai bersama.
    picks = [{t: generator.integers(0, count, count) for t in config["tasks"]} for _ in range(config["bootstrap_draws"])]

    # Selisih rata-rata task antara arm coherent dan satu pembanding.
    def difference(models, other):
        gap = {t: numpy.mean([losses[m, t]["coherent"] - losses[m, t][other] for m in models], axis=0) for t in config["tasks"]}
        draws = [numpy.mean([gap[t][p[t]].mean() for t in config["tasks"]]) for p in picks]
        return dict(difference=float(numpy.mean([g.mean() for g in gap.values()])),
                    interval95=[float(x) for x in numpy.percentile(draws, [2.5, 97.5])])

    models = list(config["models"])
    table = {f"{m}: coherent - {o}": difference([m], o) for m in models for o in ("single", "paraphrase", "wrong")}
    table["pooled: coherent - paraphrase"] = difference(models, "paraphrase")
    rules = {
        "useful": all(table[f"{m}: coherent - single"]["difference"] <= -config["minimum_gain"]
                      and table[f"{m}: coherent - single"]["interval95"][1] < 0 for m in models),
        "specific": table["pooled: coherent - paraphrase"]["interval95"][1] < 0
        and all(table[f"{m}: coherent - paraphrase"]["difference"] < 0 for m in models),
        "relations": all(table[f"{m}: coherent - wrong"]["interval95"][1] < 0 for m in models),
    }
    return dict(comparisons=table, rules=rules, passed=all(rules.values()), accuracy=accuracy,
                loss={f"{m}/{t}": {a: float(v.mean()) for a, v in value.items()} for (m, t), value in losses.items()})
