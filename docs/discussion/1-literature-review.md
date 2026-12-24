# Jev, System One and Korean AI: literature review and research gaps

Dec 24, 2026. The first sections were written in the morning; later sections report the tests and correct earlier claims.

## Verdict

**The strongest direction is a recurrent memory whose contents do not depend on how Korean text is split into tokens (direction 1).** It addresses a specific part of the hybrid backbones that Korean Jev-style models are built on, it has a Korean motivation, and no paper found here does it. Its premise is still untested, and one inference-only experiment can disprove it.

A demanding reviewer would raise three objections to the wider project:

1. **Jev itself is not a citable architecture.** TypeSafe has not published its weights, architecture or training objective. A paper can compare against Jev’s behaviour, but cannot claim to improve its architecture.
2. **The obvious ideas are already taken, many within the last three months.** Order-invariant heads, clone-invariant heads, abstention options and looped depth all appeared as preprints between October and December 2026.
3. **A new decision head alone will not carry a paper.** One controlled study found that five different heads on the same 0.6B backbone landed between 81.3% and 82.0% accuracy.

## Scope and what was checked

The reviewed literature covers 2021 to December 2026 and excludes arXiv, SSRN, Preprints.org and MDPI. Preprints appear only in the next section and in novelty checks, because a reviewer will know them even if you do not cite them as evidence.

- **Records:** the Paper records tab holds 48 papers from journals and conference proceedings. Most were read at abstract or metadata level, and each record says where full text was read.
- **Scopus status was not checked.** Scopus was not accessible. The journals listed are established titles, but confirm each one, and especially each conference proceedings volume, in the Scopus source list before citing it as indexed.
- **Open access is mixed.** ACL Anthology, NeurIPS and ICLR papers are free to read. The two IEEE surveys and the Knowledge-Based Systems paper are not marked as open access.
- **“No paper found” is not proof of novelty.** It means targeted searches on 24 December 2026 returned nothing closer than the work named. This field changes weekly, so repeat the search before submission.

## Jev and its Korean versions (not reviewed literature)

**Nothing in this section meets your source rules.** It consists of vendor pages, model cards, repositories and preprints, and should be cited only as such.

### What Jev is

TypeSafe [released Jev on 15 September 2026](https://thakicloud.com/tech-blog/en/research/k-decision-jev-korean-comparison/). It reads a state plus questions and returns probabilities for three question types: Choice, Noul (yes or no) and Score. [TypeSafe says](https://typesafe.ai/blog/introducing-system-one-models-and-jev) it produces all outputs in parallel and was trained with “Reinforcement Learning for Calibrated Decisions”, but gives no method details.

An [outside probe](https://archerhume.com/posts/jevs-architecture-unmasked/) could not determine whether the backbone is causal or bidirectional, or what the readout is. Any diagram of Jev’s internals is therefore a guess.

### Korean implementations

| Model | What is documented | What is missing or weak |
| --- | --- | --- |
| [Xevn-4B](https://github.com/Nhahan/Xevn) | Built on Qwen3.5-4B; one forward pass; per-type temperatures; up to 26 options | Training data, loss and head are not described in the repository, which holds only documentation. Results are self-reported. The README bolds Xevn’s column even where it loses: CSAT-QA 68.8 against 69.4, CLIcK 66.5 against 67.3, KMMLU-1035 50.1 against 51.0 |
| [K-Decision](https://thakicloud.com/tech-blog/en/research/k-decision-jev-korean-comparison/) (ThakiCloud, kd-4b-ko-v0) | Qwen3.5-4B-Base, rank-16 LoRA, pointer head, after the open Kev recipe | One version trailed Jev by 8.4 points on 119 unseen Korean policy questions; a later one trained on synthetic policy data matched it (93.5% against 93.3%). The posts read here do not state the loss or any calibration metric |
| [hdatf-Decision-4B-ko](https://github.com/hdatf-admin/hdatf-Decision-4B-ko-v1) | Qwen3.5-4B lineage, three averaged LoRA runs, cross-entropy, temperature 2.53 | About 42% of training data comes from the same sources as its evaluation sets. The temperature was chosen after a toxicity benchmark scored zero |
| [ko-decision-bench](https://github.com/phykn/ko-decision-bench) | Seven Korean tasks, 200 questions each, eight models | Flags possible training overlap for several models. Pooled calibration error ranges from 0.054 to 0.232 |

All three Korean models adapt a Qwen3.5-4B backbone. **No Korean Jev-style model found here changes the architecture for Korean.**

### The open System One prototype

[mpuig/system-one](https://github.com/mpuig/system-one) reads letter logits from an existing model and applies a restricted softmax. Its most useful result is negative: at a threshold of 0.9, confident errors rose from about 2% on familiar data to 14-19% on unfamiliar data.

### Preprints that set the novelty bar

| Preprint | What it already claims |
| --- | --- |
| [Small Heads, Strong Decisions](https://arxiv.org/html/2611.15592v2) | Five heads tie; backbone size matters most; bidirectional attention hurts, without explanation |
| [Narrow Decision Models](https://arxiv.org/pdf/2610.25553) | Block masks, order-invariant set head, abstention, answers composed through a fixed rubric |
| [Removing Position Bias in Decision Models](https://arxiv.org/abs/2612.17970) | Masks do not reach Gated DeltaNet layers; gives each option a fresh recurrent state |
| [TrieDecision](https://www.alphaxiv.org/abs/2612.30851) | Forks recurrent state per question and option, then compares options with a set encoder |
| [Clone-Invariant Choice Heads](https://arxivsignals.io/papers/2611.39947) | Stops duplicate options from splitting probability |
| [Decision sink](https://hypepaper.app/papers/e2157eab-87e8-41b1-a70b-3f94c28492a1) | An abstention option cuts confident errors without evidence from 33-39% to 2-4% |
| [LEV](https://arxiv.org/html/2610.20951v1) and [NESTONE](https://www.alphaxiv.org/abs/2611.16321) | Looped depth and early exits for decision models |
| [UniJev](https://arxiv.org/pdf/2610.25784) | A supervised calibration stage; reinforcement recipes gave inconsistent gains |
| [Coherence benchmark](https://www.alphaxiv.org/abs/2610.jevbench-metamorphic-coherence-testing) | 50 consistency relations over 21 models; an input-ignoring baseline is more coherent than all of them |
| [Irrelevant alternatives test](https://arxiv.org/html/2610.16655v1) | Adding any option shifts Jev’s log-odds by 0.20-0.52 nats |
| [Multilinguality in Hybrid Attention LLMs](https://arxiv.org/pdf/2609.35378) | Layer order affects multilingual learning; Korean and token-count effects on memory are not tested |

## What the reviewed literature establishes

Full records with authors, DOI, data and limitations are in the Paper records tab.

| Area | What is settled | What is not |
| --- | --- | --- |
| Jev and System One | Fast and slow solvers can be arbitrated (SOFAI, 2025) | No indexed paper on Jev was found |
| Non-autoregressive inference | Parallel output is well surveyed (TPAMI 2023) and works for extraction (GLiNER) | Dependencies between several typed answers |
| Structured probabilistic decisions | Option-order bias is measured (PriDe) and removable in attention-only models (Set-LLM) | Consistency inside one pass; ConCoRD needs a second model and a solver |
| Korean architectures | Jamo and morphology-aware inputs raise accuracy (KOMBO, BTS) | Whether they affect calibration. Han2Han found no separable benefit from sub-character embeddings |
| Korean-English models | Vocabulary expansion and mixed-language reasoning help | Calibration across the two languages in single-pass models |
| Gated DeltaNet and hybrids | Gating plus the delta rule beats earlier linear models | Behaviour when token boundaries change |
| Experts and conditional computation | Routing by word identity works in English (MoWE) | Routing for agglutinative languages |
| Calibration | Non-English is worse calibrated; layer choice, temperature and label smoothing help | How much of the gap is due to segmentation |
| Selective prediction | Early exits can be made monotone or risk-controlled | Calibration at every exit from one training condition |
| Lightweight models | Modern encoders run on common GPUs (ModernBERT) | An equivalent Korean decision baseline |

Two papers change how you must evaluate. [Accuracy-controlled evaluation](https://aclanthology.org/2026.emnlp-main.1144/) shows calibration rankings can reverse once accuracy is matched. [KBS](https://aclanthology.org/2026.aacl-long.198.pdf) shows raw machine-translated Korean tests understate models by 2.35 to 6.91 points on ARC.

## Unsolved problems and architectural limits

1. **Answers do not obey probability rules.** Complements often fail to sum to one, and the [benchmark that shows this](https://jevbench.github.io/) proposes no fix.
2. **Options distort each other.** Adding an irrelevant option moves Jev’s odds between two others. Full isolation removes this, but separate yes/no questions [cost about 8.7 accuracy points](https://arxiv.org/html/2610.16655v1).
3. **Attention masks do not control recurrent layers.** Qwen3.5 uses [three Gated DeltaNet layers per attention layer](https://arxiv.org/html/2612.28608), so most of the network carries order-dependent state.
4. **Memory decays per token, not per unit of meaning.** This follows from the published update rule. Its effect on Korean decisions has not been measured.
5. **Calibration does not survive a change of domain.** Temperature fitting repairs it only after new labels arrive.
6. **Reported confidence is not a probability of being right.** An [audit](https://arxivsignals.io/papers/2611.12521) describes it as a fixed transform of the distribution’s spread.
7. **Arithmetic on quantities fails.** K-Decision stayed [near 51% on interest-rate items](https://thakicloud.com/tech-blog/en/research/k-decision-4b-numeric-contrast-pairs/) despite 1,032 training examples.
8. **The bidirectional deficit is unexplained.** Bidirectional attention lowered accuracy in every pooling setting of one study, for reasons its author leaves open.

## Where Korean matters architecturally

A reviewer will ask why the work needs Korean rather than any language. Four properties give a real answer:

| Korean property | Why it stresses a decision model | Direction |
| --- | --- | --- |
| Several morphemes join in one space-delimited word (eojeol), and spelling or typos can change its token split | The same meaning can cause a different number of memory updates | 1 |
| Negation has several forms and can be doubled, as in 없지 않다 (“not absent”) | Two negations should cancel, but learned operators in English do not | 2 |
| Numbers group by ten thousand (만, 억), so 원 and 만원 differ by four orders of magnitude | One character can flip whether a limit is exceeded | 4 |
| Case particles mark roles, so arguments can move | Position-based attention treats harmless reordering as a change | 5 |

Speech level and honorifics are weaker motivations. They are good test perturbations, but no mechanism specific to them held up here.

## Eight research directions

Scores run from 1 (weak) to 5 (strong) and are this review’s judgement. Feasibility assumes about 8 GB of GPU memory and backbones up to roughly 0.8B parameters.

| Rank | Direction | Originality | Significance | Feasibility | Korean value | Q1 fit |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Segmentation-consistent delta memory | 4 | 4 | 4 | 5 | 5 |
| 2 | Involutive polarity operator | 3 | 4 | 5 | 5 | 4 |
| 3 | Coherence projection across questions | 3 | 5 | 4 | 2 | 4 |
| 4 | Unit-equivariant ordinal readout | 3 | 3 | 5 | 4 | 4 |
| 5 | Case-keyed argument order | 4 | 3 | 3 | 5 | 3 |
| 6 | Depth-martingale exits | 3 | 4 | 4 | 1 | 3 |
| 7 | Simultaneous option write in recurrent layers | 3 | 3 | 4 | 1 | 3 |
| 8 | Function-morpheme routing | 2 | 2 | 3 | 4 | 2 |

### 1. Segmentation-consistent delta memory

- **Mechanism:** Gated DeltaNet applies a decay gate at every token. Replace it with a decay budget per eojeol, shared among its tokens so the total is the same however many there are. Commit the word’s memory writes together at its boundary.
- **Why it matters:** it turns tokenization invariance from a data-augmentation trick into a property of the recurrence. Decay is then exactly independent of token count; content is only approximately so.
- **Closest work:** Gated DeltaNet (ICLR 2025), marginalising over tokenizations (EMNLP 2024), and the multilingual hybrid preprint, which does not test memory decay against token count.
- **Reviewer’s attack:** pretrained gates may already compensate, so the problem may not exist.
- **Stop if:** re-splitting identical Korean text moves decision probabilities no more in recurrent layers than in attention layers. This needs inference only.

Two further works narrow this claim. [GRU-D](https://doi.org/10.1038/s41598-018-24271-9) (Scientific Reports 2018) feeds elapsed time intervals into a recurrent unit, and [SDG](https://arxiv.org/abs/2611.26637) applies decay once per chunk in Gated DeltaNet. Neither abstract mentions linguistic units or invariance to token splits, so that is the part to claim.

### 2. Involutive polarity operator

- **Mechanism:** write a yes/no logit as polarity times content. Polarity is the product of (1 − 2q) over detected negators, where q is the probability that a negator applies to the predicate. Two certain negations then cancel exactly.
- **Why it matters:** [learned polarity operators are not involutions](https://aclanthology.org/2025.conll-1.20.pdf), and Korean models [lose accuracy under negation](https://aclanthology.org/2026.findings-acl.324/). This makes the property structural.
- **Closest work:** R-BSL and the contrastive negation paper cited in your repository as CL-GSAN. By their abstract and title, both detect negation and do not compose it. It is also the most natural extension of the repository’s current head.
- **Reviewer’s attack:** natural negation is often not a clean flip, as with “not bad” or a neutral inference label. Limit the claim to sentential negation and report the exceptions.
- **Stop if:** an ordinary head trained on the same negation pairs handles held-out double negation equally well.

A November 2026 preprint, the [Polarity Composition Hypothesis](https://arxiv.org/abs/2611.23185), finds that language models already compose polarity internally in inference tasks. It analyses existing models. The remaining claim is a head that guarantees the composition, tested on Korean.

### 3. Coherence projection across questions

- **Mechanism:** a small layer predicts logical relations between questions (complement, implication, partition), then moves the joint answer to the nearest distribution that satisfies them, using a fixed number of differentiable steps. With no relation detected, answers are unchanged.
- **Why it matters:** for correct linear constraints, this projection cannot increase the divergence from a true distribution that satisfies them. That gives the paper a theorem as well as an experiment.
- **Closest work:** ConCoRD (EMNLP 2022) uses an external model and a discrete solver. Narrow Decision Models composes answers through a frozen, hand-given rubric.
- **Reviewer’s attack:** coherence is easy to game, since an input-ignoring model scores highest. Report coherence at matched accuracy and log loss.
- **Stop if:** projection with hand-given correct relations does not lower log loss.

Two further works narrow this claim. [Semantic Probabilistic Layers](https://proceedings.neurips.cc/paper_files/paper/2022/hash/c182ec594f38926b7fcb827635b9a8f4-Abstract.html) (NeurIPS 2022, seen by title only) must be read before claiming a constraint-satisfying output layer. A [forecasting preprint](https://arxiv.org/abs/2611.17735) reports that plain projection onto consistent forecasts can reduce accuracy, which makes the stop test essential.

### 4. Unit-equivariant ordinal readout

- **Mechanism:** encode each quantity as log-magnitude plus an additive unit offset (만 adds 4 in base 10), and score each rung from the difference between state and threshold. Rescaling both sides then cannot change the answer.
- **Why it matters:** it targets the unit-flip cases that K-Decision treats with extra training pairs.
- **Closest work:** rank-consistent ordinal regression (2023), NumeroLogic (EMNLP 2024, [seen by title only](https://aclanthology.org/2024.emnlp-main.12/)), and a [preprint on numerical representation invariance](https://arxiv.org/html/2609.25009), also seen by title only.
- **Reviewer’s attack:** a parser and a comparison rule would do this. The model must win where quantities are hedged, implied or spread across sentences.
- **Stop if:** a rule-based parser matches it on real documents.

Exact units equivariance already exists for machine learning in general: [Dimensionless machine learning](https://jmlr.org/papers/v24/22-0680.html) (JMLR 2023, seen by title only). The remaining claim is reading quantities and rungs from text, so the equivariance itself is not new.

### 5. Case-keyed argument order

- **Mechanism:** within a clause, replace distance-based position between arguments and predicate with a bias keyed to case role. Fall back to ordinary positions when a particle is missing.
- **Why it matters:** it gives partial, linguistically conditioned order invariance, where existing work treats order invariance as all or nothing.
- **Closest work:** Set-LLM, the TACL 2021 study of free-order languages, and a [Korean preprint on word order and case markers](https://arxiv.org/abs/2407.09184).
- **Reviewer’s attack:** reordering changes emphasis, and large models may already cope.
- **Stop if:** meaning-preserving reordering barely moves a 0.6B baseline.

### 6. Depth-martingale exits

- **Mechanism:** train each exit’s probability to equal the expected value of the next exit’s, given the current hidden state.
- **Why it matters:** if the last exit is calibrated and this condition holds, every exit is calibrated, including under a stopping rule that depends on the input.
- **Closest work:** conditional monotonicity (NeurIPS 2023), LEV and NESTONE, plus a [preprint on martingale-consistent learning](https://arxiv.org/html/2605.11846v1), seen by title only. This area is crowded.
- **Stop if:** per-exit temperatures match it, as LEV already uses them.

### 7. Simultaneous option write in recurrent layers

- **Mechanism:** fork the recurrent state for each option, then merge all options in one regularised block update instead of one after another.
- **What was checked:** in a random-matrix test (200 trials, five options), reordering changed the sequential update by 39% of its size on average. The block update changed by less than 1e-15 and equals the standard rule for a single option.
- **Closest work:** TrieDecision and the position-bias paper already isolate options, and TrieDecision compares them after the backbone. Only comparison inside the recurrent layers remains open.
- **Reviewer’s attack:** TrieDecision’s set encoder added about 0.8 points, so the room for gain is small.
- **Stop if:** it does not beat a set encoder placed after the backbone.

### 8. Function-morpheme routing

- **Mechanism:** send particles and endings through a narrow feed-forward path and content morphemes through a wide one.
- **Closest work:** Mixture of Word Experts (NAACL 2024).
- **Reviewer’s attack:** endings carry negation and modality, so the cheap path may discard what decisions need. Keep this as an ablation, not a paper.
- **Stop if:** a random split at equal cost performs as well.

## Rejected ideas

| Idea | Why it fails |
| --- | --- |
| Fine-tune a 4B model on Korean decisions | Done by Xevn, K-Decision and hdatf; no architectural contribution |
| Order-invariant decision head | Done by Set-LLM, Narrow Decision Models, TrieDecision and the position-bias paper |
| Head that resists duplicate options | Done by Clone-Invariant Choice Heads |
| “None of these” or abstention option | Done by the decision sink and Narrow Decision Models |
| New pointer, cosine or bilinear head | Five heads tied at 81.3-82.0% on one backbone |
| Jamo encoder added to a decision model | Jamo injection exists (KOMBO, [SCRIPT](https://arxiv.org/html/2604.12377v1)), and Han2Han found no separable effect. The rest is a combination |
| Choosing a better layer for Korean calibration | Done across 100+ languages by LACE |
| New temperature or reinforcement recipe | Crowded, and gains are inconsistent in matched tests |
| Exact side memory for what the recurrent state forgets | A [preprint with this aim](https://arxiv.org/html/2607.02303v1) exists (seen by title only) |
| Mixture of Experts plus Gated DeltaNet plus Korean data | A list of components without a hypothesis |
| Training on Jev’s outputs | Copies a closed system, and its terms need checking first |

The repository’s own assessment also stopped or set aside five directions: linear against adapter heads on frozen Qwen, shared source sentences in SentiNeg, calibration transfer from KLUE-NLI to KorNLI, literal against natural premises, and premise removal as a confidence signal. **None of the eight directions repeats them.** Direction 1 must avoid drifting into the third, which already measured threshold transfer.

## Research gap matrix

“Open” means no closer work was found in these searches. “Narrow” means only a specific part remains.

| # | Architectural gap | Closest work checked | What remains | Status | Direction |
| --- | --- | --- | --- | --- | --- |
| 1 | Recurrent decay depends on token count | Gated DeltaNet; GRU-D; SDG; multilingual hybrids preprint | Decay and writes tied to linguistic units | Open | 1 |
| 2 | Double negation does not cancel by construction | Kletz 2025; Polarity Composition Hypothesis; R-BSL; KoNUBench | Exact composition inside a probability head | Narrow | 2 |
| 3 | Linked answers can contradict each other | ConCoRD; Semantic Probabilistic Layers; Narrow Decision Models; coherence benchmark | Learned relations with differentiable projection in one pass | Narrow | 3 |
| 4 | Ordinal answers change with the unit used | Exact units equivariance (JMLR 2023); rank-consistent ordinal regression; NumeroLogic | Exact unit equivariance for rungs described in text | Narrow; read the works seen by title only | 4 |
| 5 | Harmless Korean reordering alters positions | Set-LLM; TACL 2021; Korean word-order preprint | Partial invariance conditioned on case | Open | 5 |
| 6 | Exits need separate calibration | Conditional monotonicity; LEV; NESTONE | One training condition covering all exits | Narrow | 6 |
| 7 | Options are compared only after recurrent layers | TrieDecision; position-bias paper; PICASO | Order-free interaction inside those layers | Narrow | 7 |
| 8 | Every morpheme costs the same compute | Mixture of Word Experts | Routing by grammatical function | Open, low value | 8 |
| 9 | Confidence is a transform of spread, not of correctness | Jev audit; selective-prediction surveys | A separate correctness estimate in the same pass | Narrow: NESTONE’s gate already predicts correctness | None |
| 10 | Calibration breaks under domain shift | system-one results; UniJev; multilingual calibration papers | Shift-aware calibration without target labels | Crowded | None |
| 11 | Order of recurrent and attention layers hurts multilingual learning | Multilingual hybrids preprint | Test on Korean and on decisions | Open, but needs pre-training beyond 8 GB | None |
| 12 | Bidirectional attention lowers decision accuracy | Small Heads; TrieDecision, which reports the opposite within blocks | A causal explanation of the conflict | Open; explanatory paper | None |

Gap 12 deserves attention as a backup. Two preprints disagree, the experiment fits a small GPU, and an explanation would be useful even without a new model.

## Recommended next steps

1. **Run the stop test for direction 1 first.** Re-split the same Korean sentences several ways, and compare probability changes between a hybrid and an attention-only backbone of similar size.
2. **If it fails, move to direction 2.** It reuses the repository’s negation work and needs the least compute.
3. **Read four works in full before claiming novelty:** KRongBERT, the Knowledge-Based Systems negation paper, NumeroLogic and the position-bias preprint. Only a title, metadata or abstract was available for each.
4. **Ask whether your institution counts conference proceedings.** Most relevant work appears at ACL, EMNLP, NeurIPS and ICLR, which are not journals with quartiles. *Information Processing and Management* and *Knowledge-Based Systems* have both published closely related work. Check their current quartiles in Scopus.

## Update, 24 December 2026: what a bare Korean “yes” or “no” means

The strongest Korean-language candidate from the wider search is the bare answer to a negative question. After "회의에 안 갔어?" (“didn’t you go to the meeting?”), a bare "아니" (“no”) means the person did go, the opposite of English “no”. Both small models tested get this wrong almost every time. It extends the double-negation direction instead of replacing it. Word memory (direction 1) and coherence (direction 3) have since failed their no-training tests.

### No-training pilot

Twenty-four everyday events, each asked in both option orders. The model chooses which of two statements is true.

| Dialogue | Correct reading | Qwen3.5-0.8B | Qwen3.5-2B |
| --- | --- | --- | --- |
| Positive question, 응 | did | 100% | 100% |
| Positive question, 아니 | did not | 96% | 100% |
| Negative question (안), 응 | did not | 100% | 92% |
| Negative question (안), 아니 | did | 0% | 8% |
| Same, spelled out: 아니, 갔어 | did | 46% | 100% |
| English “Didn’t you…?”, No | did not | 100% | 100% |
| English “Didn’t you…?”, Yes | did | 96% | 100% |

The 2B model is right every time once the answer is spelled out, so what it misses is the meaning of the bare word. For the 0.8B model the spelled-out form is also weak, so its failure is less specific.

### Why the correct reading is not always the same

- **Short negation (안 갔어?):** a published experiment found that answers mostly follow the truth of the negative statement, as in the table. The preference is clearer for 응 than for 아니.
- **Long negation (가지 않았어?):** the same experiment found mostly the opposite pattern, where 응 means “did”. Context can shift either form.
- **Consequence:** counting negations is not enough. The rule depends on the form of the negation, which a plain cancelling layer does not represent.

Source: Kim, Kim and Nam, “Variations in answering negative polar questions in Korean: An experimental study”, [Lingua 310, 2024](https://www.sciencedirect.com/science/article/abs/pii/S0024384124001232). Read through its abstract, highlights and an author copy. Its test answers paired 응 or 아니 with a full clause, so applying the result to a bare word is an inference.

### Proposed mechanism

The layer reads three quantities from the frozen model: the polarity of the answer word (a), the polarity of the question (s), and an anchor weight (w) that depends on the form of the negation. The decision score is a × ((1 − w) + w × s). With w = 1 the answer agrees or disagrees with the negative statement, the Korean short-negation pattern. With w = 0 it refers to the event itself, the English pattern. The same sign product handles double negation inside one sentence.

The testable claim is that one operator covers both cases: learn from simple sentences, then read unseen double negation and unseen answers to negative questions.

### Early check on ordinary heads

A linear head on frozen features, tested on held-out events, scored 0% to 2% (0.8B) and 2% to 17% (2B) on 안 + 아니 when that combination was missing from training. With all four combinations in training it reached 54% to 67% and 69% to 79%. The ranges cover three layers. The sample is small, a linear head is the weakest baseline, and the proposed layer has not been trained, so there is no evidence yet that it does better.

### Closest work found

| Work | What it covers | What it leaves open |
| --- | --- | --- |
| [Same Judgment, Different Yes](https://arxiv.org/pdf/2610.28066) (preprint, October 2026) | How models themselves say yes or no to negative questions in six languages, Korean included, long negation only | Understanding someone else’s bare answer; short negation; any model change |
| [Interpreting Indirect Answers to Yes-No Questions in Multiple Languages](https://preview.aclanthology.org/dashboard/2023.findings-emnlp.146) (Findings of EMNLP 2023) | Indirect answers in nine languages, Korean included | Bare yes or no after a negative question is not treated separately |
| [Modeling Answering Strategies for the Polar Questions across Languages](https://aclanthology.org/Y17-1001.pdf) (PACLIC 2017) | A formal grammar account of Korean and English | No neural model or test |

Searches on 24 December 2026 found no neural layer for this problem. That is not proof that none exists.

### What a strict reviewer would attack

- **A lookup table solves it.** Question polarity and answer word give four cases. The study must therefore include mixed negation forms, unseen combinations and sentences where counting fails, with a rule-based baseline.
- **Bigger models may not have the problem.** Only 0.8B and 2B were tested.
- **The fix may be ordinary training.** Stop if an ordinary nonlinear head matches the new layer on unseen combinations.
- **Korean usage varies.** Answers after long negation depend on context, so fixed labels are safest for short negation.

### Other candidates

| Candidate | Outcome |
| --- | --- |
| Routing bills to committees when their remits change | Out of scope: a civic topic, not a Korean-language problem |
| Identifying a dropped subject from honorific -시- | Set aside after a title-level search showed several recent studies on honorifics and null subjects |
| Korean number units (만, 억) | Set aside: close to direction 4, already marked narrow |

## Novelty check, 24 December 2026: what one layer for double negation and 응/아니 can claim

The sign-product layer is not new as mathematics or as an idea. What survives is narrower: showing that one such layer, trained only on texts with at most one negation, carries over to unseen double negation and to bare Korean 응/아니 inside a one-pass decision model. That claim holds only if the joint test now running passes.

### Claim that survives

> We attach a query-relevant sign-product head to a frozen one-pass decision model. Trained on Korean texts with at most one negation word, the same head generalises to unseen double negation within a sentence and to bare 응/아니 replies to short-negation (안) questions across turns. To our knowledge, no earlier study tests this transfer.

Two parts look unclaimed in the searches: testing whether a model understands someone else’s bare 응/아니 after a negative question, and testing transfer from sentence negation to dialogue answers with one layer.

### Claims to drop

| Do not claim | Why |
| --- | --- |
| A new operator, or the first exact cancellation | [QuasiNet](https://arxiv.org/pdf/2401.06137) uses factors 1 − d(1 − h). With h = −1 this is exactly 1 − 2d, our layer |
| First to flip polarity once per negator | [Choi and Cardie, EMNLP 2008](https://aclanthology.org/D08-1083/) and a baseline in [Nakagawa et al., NAACL 2010](https://aclanthology.org/N10-1120/) already do this for sentiment |
| First to describe polarity as a product of signs in language models | [Polarity Composition Hypothesis](https://arxiv.org/pdf/2611.23185), November 2026 |
| Ordinary transformers cannot learn cancellation | [Sullivan, EACL 2024](https://aclanthology.org/2024.eacl-long.116.pdf): three RoBERTa-large models did, and extended it to unseen depths |
| The best way to handle double negation | Our own test: an ordinary head shown double negation in training scores 95.8% and 94.8%, against 83.8% and 82.1% for the layer |
| First Korean negation benchmark or study | [Thunder-KoNUBench](https://aclanthology.org/2026.findings-acl.324.pdf), Findings of ACL 2026 |

### What each close work does and leaves open

| Work | What it does | Difference that remains |
| --- | --- | --- |
| Polarity Composition Hypothesis (Doan, Hiraoka, Nwadike, Inui; preprint) | Finds that Qwen3-8B and Phi-4 Mini compare event match and polarity sign internally; English | Trains no layer; no double negation or dialogue |
| [Same Judgment, Different Yes](https://arxiv.org/html/2610.28066) (Huang, Lu, Cai; preprint) | Measures which “yes” models produce after negative questions, in six languages | Does not test understanding of another speaker’s answer; Korean uses long negation only |
| [Polarity inversion operators in PLM](https://aclanthology.org/2025.conll-1.20) (Kletz, Amsili, Candito; CoNLL 2025) | Learns operators that flip a verb’s polarity in English BERT | They are not their own inverse, repeated use degrades representations, and no double-negation sentence is tested |
| Thunder-KoNUBench (Jung et al.; Findings of ACL 2026) | 4,784 Korean items, 47 models, fine-tuning | No double negation, negative questions or dialogue found in it; proposes no layer |
| [R-BSL](https://aclanthology.org/2023.findings-acl.379) (Wu, Sun; Findings of ACL 2023) | Finds the scope of each negation word separately | Does not combine scopes into a decision |
| [CL-GSAN](https://www.sciencedirect.com/science/article/pii/S0950705123003258) (Zhu et al.; Knowledge-Based Systems 2023) | Detects negated biomedical facts with gated attention and contrastive learning | Not established: only the abstract and introduction were open |
| Sullivan (EACL 2024) | Stacks “it is not true that” up to five times and more; trains on shallow depths, tests deeper ones | English prefixes only, no new layer. The nearest precedent for our held-out test |
| [ScoNe](https://arxiv.org/pdf/2305.19426) (She et al.; ACL 2023) | Tests zero, one and two negations, in and out of scope | Two negations are in the training data; no layer |
| [Differentiable natural logic](https://aclanthology.org/2020.coling-main.101.pdf) (Feng et al.; COLING 2020) | Projects logical relations softly through a sentence | Suppresses the negation relation, partly because its data lack double negation |

### Comparisons the paper now needs

- **Product-layer baseline:** a QuasiNet-style layer on the same features. Without it, a reviewer can call the head a known layer applied to Korean.
- **Counting rule:** flip once per relevant negator, as in Choi and Cardie.
- **Fine-tuned Korean encoder:** trained on at most one negation and tested on two, following Sullivan. Frozen-feature heads alone are weak opponents.
- **No negator labels:** the head is told in training which negators matter. Show how much of the gain depends on that.

### What this means for a Q1 paper

The contribution is stronger as a study of generalisation in Korean decisions than as a new architecture. A paper that presents the layer itself as the main novelty is likely to be rejected once a reviewer finds QuasiNet or the 2008 sentiment rules.

### Limits of this check

- Texts were read by targeted extraction from their full pages, not line by line. Check quotations against the PDF before citing.
- **Not read in full:** CL-GSAN (behind a paywall) and [Learning High-Dimensional Parity Functions with Product Networks](https://arxiv.org/html/2605.28612) (the page could not be opened). The second may be another precedent for the layer.
- **Not read beyond the abstract:** [Park’s 2023 dissertation](https://scholarcommons.sc.edu/etd/7347) on answers to negative questions in English and Korean.
- QuasiNet and the two late-2026 studies are preprints, so cite them as competing work, not as indexed evidence.

## Form- and turn-dependent negation, 24 December 2026: not a new layer, but a strong new test

A layer whose negation effect depends on its form (안 or -지 않-) and on the speaker’s turn does not hold up as a new mechanism. The language pattern behind it is real, though, and it can be measured in ordinary Korean conversations with no human checking. The models tested misread it.

### Why it is not a new mechanism

The question is whether an event happened, and 응 and 아니 push the answer in opposite directions. Let a be +1 for 응 and −1 for 아니. If the two words mirror each other, every rule based on form, turn, speaker or context can be written as:

> score = a × g(context), with g between −1 and 1, which equals a × (1 − 2q(context))

That is the existing layer, whose q is already computed from context. Two routes were considered:

| Version | Outcome |
| --- | --- |
| A separate strength per negation form or turn | Same as the existing layer with a different q |
| Choosing which statement the answer refers to, “went” or “did not go”, as linguists describe it | The weighted choice gives a × (1 − 2 × weight on “did not go”), again the same layer |

The one escape is a pattern where 응 and 아니 do not mirror each other. The data below hold too few 아니 answers after -지 않- to show that (3 cases).

### Closest work

| Work | Overlap |
| --- | --- |
| [Teng, Vo and Zhang, EMNLP 2016](https://preview.aclanthology.org/moar-dois/D16-1169.pdf) | A signed weight for each negation word, computed from context, for sentiment |
| [Qian et al., ACL 2017](https://aclanthology.org/P17-1154/) | A separate learned transformation for each negation word, for sentiment |
| [Roelofsen and Farkas, Language 2015](https://projects.illc.uva.nl/inquisitivesemantics/assets/files/papers/RoelofsenFarkas2014_Language-final.pdf) and [Krifka, SALT 2013](https://journals.linguisticsociety.org/proceedings/index.php/SALT/article/download/2676/2422/) | Linguistic theories of how yes and no pick up an earlier statement; not neural models |
| [Circa, EMNLP 2020](https://aclanthology.org/2020.emnlp-main.601.pdf) | English indirect answers; bare yes and no are left out by design |

The searches found no neural model that handles bare 응/아니 by negation form. That gap is in the task and the evidence, not in the layer.

### What Korean speakers do

Many speakers explain themselves after a bare yes or no. Their own next clause supplies the label, and removing it leaves a bare answer. A script searched 2.3 million utterances for questions whose final verb is negated and whose answer repeats that verb.

| Question form | Answer | Cases | Event is true | 95% interval |
| --- | --- | --- | --- | --- |
| 안 | 응/네 | 359 | 26% | 21% to 30% |
| 안 | 아니 | 34 | 94% | 81% to 98% |
| -지 않- | 응/네 | 155 | 90% | 84% to 94% |
| -지 않- | 아니 | 3 | 3 of 3 | too few |
| -진/-지는/-지도 않- | 응/네 | 43 | 44% | 30% to 59% |
| -진/-지는/-지도 않- | 아니 | 4 | 2 of 4 | too few |

The same word 네 usually means “no, it did not happen” after 안 and “yes, it is so” after -지 않-. Adding the particle 는 or 도 makes the answer unpredictable from form alone. This supports the direction reported in Lingua 2024, using conversations instead of ratings.

### What the models do with the bare answer

Accuracy against the speaker’s own clarification, no training, up to 110 cases per row.

| Case | 0.8B, bare | 2B, bare | 0.8B, with the clause | 2B, with the clause |
| --- | --- | --- | --- | --- |
| 안 + 네 (110) | 36% | 70% | 63% | 84% |
| 안 + 아니 (34) | 56% | 12% | 82% | 85% |
| -지 않- + 네 (110) | 65% | 56% | 92% | 99% |

The 2B model again fails on 안 + 아니, now in real questions. After -지 않- it is close to guessing, although speakers agree 90% of the time.

### Recommendation

- **Stop** point 3 as an architecture claim.
- **Keep** the pattern as the paper’s Korean-specific evidence and as a test on real questions. It answers the criticism that all test sentences were written by script.
- **Cheap test that could still revive it:** find at least 50 cases of -지 않- + 아니. If the event is true at least 40% of the time, 응 and 아니 do not mirror each other and the present layer cannot represent the pattern with one shared q. If it is near 10%, the idea is finished.

### Limits

- **Label noise:** labels come from a script. Some are wrong, mostly “true” labels after 안 + 네, so 26% is probably too high. The checking was done by script and by Claude reading samples.
- **Selection:** only speakers who repeated the verb are counted. People who give a bare answer may behave differently.
- **Source:** the [dialogue set](https://huggingface.co/datasets/nayohan/141_korean_multi_session_dialogue) states no licence. Its name suggests AI Hub data, which was not confirmed. Settle the terms before using it in the paper, and do not put its text in the public repository.
- **Models:** only two sizes of one model family were tested.

## Replacement idea, 24 December 2026: what 네 and 아니 mean in real Korean conversation

The double-negation layer was stopped under its own rules. The best replacement found is a study on real data: read what a bare Korean yes or no means, using labels that speakers supply themselves. The data have a clear licence, and the problem is still there at 4B. It is a new-data and new-finding paper, not a new architecture.

### The data are real and licensed

| Source | Can the paper use it? | Why |
| --- | --- | --- |
| [kr-hearings-data v10.3](https://github.com/kyusik-yang/kr-hearings-data): minutes of the Korean National Assembly | Yes, with attribution | Its README releases the data under CC BY 4.0. The Assembly’s [copyright policy](https://open.assembly.go.kr/portal/policy/copyRightPage.do) also allows free use of its own marked works |
| The multi-session dialogues used in the previous section | No | They match the name of an [AI Hub dataset](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&dataSetSn=71630) that only Korean nationals can request, and AI Hub’s [policy](https://www.aihub.or.kr/intrcn/guid/usagepolicy.do?currMenu=151&topMenu=105) bars passing its data on without approval |

Six Assembly terms were searched, about 14 million speaker turns. These are formal hearings, so the results describe that register, not casual chat.

### What speakers mean

The label comes from the speaker’s own next clause: "검토 안 하셨습니까?" "아닙니다. 검토를 했습니다." Generic verbs such as 그렇다 and 맞다 are left out.

| Question form | Answer | Cases | Event is true | 95% interval |
| --- | --- | --- | --- | --- |
| 안 | 예 | 1,573 | 16% | 15% to 18% |
| 안 | 아니 | 178 | 86% | 80% to 90% |
| -지 않- | 예 | 1,456 | 85% | 83% to 87% |
| -지 않- | 아니 | 68 | 69% | 57% to 79% |

After -지 않-, both yes and no usually mean the event is true. The two words do not mirror each other there. That passes the revival test set in the previous section, on 68 cases, but an ordinary trained head can also learn it, so it does not justify a new layer.

### The problem is still there at 4B

Untrained models, 20 to 30 cases per cell, so each figure is rough.

| Case | 2B, bare | 4B, bare | 2B, with the clause | 4B, with the clause |
| --- | --- | --- | --- | --- |
| 안 + 예 | 87% | 86% | 90% | 95% |
| 안 + 아니 | 23% | 29% | 65% | 85% |
| -지 않- + 예 | 77% | 91% | 95% | 100% |
| -지 않- + 아니 | 47% | 38% | 80% | 90% |

### The main weakness

A table with four rows (question form by answer word) is right 83.9% of the time. Small heads trained on 0.8B features reached 77% to 81%, and a word-pattern classifier 82%. They rank cases better than the table (area under the curve 0.85 to 0.88 against 0.83), so the wording carries extra information, but accuracy does not yet show it. This used 1,146 cases, split by meeting.

**Gate before building the paper:** train on all usable cases and test on unseen meetings. Continue only if the model beats the four-row table by at least 3 points, with the 95% interval above 0. Otherwise stop.

### Novelty

The searches found linguistic experiments on this question, a study of how models themselves say yes, and English work on indirect answers. None used speakers’ own explanations as labels for bare Korean answers, and no corpus count of this pattern was found. A [Korean journal article](https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE06521633) on replying to negative questions in English and Korean was seen only as a title and must be read first.

### Ideas checked and dropped

| Idea | Why it was dropped |
| --- | --- |
| Read Korean word by word: keep only the last token of each word after the early layers | No better than dropping tokens at random. At layer 8, agreement with the full model was 87% against 90% on film reviews (68 texts) |
| Decide before the sentence-final verb | The core method is published: [Incremental Sequence Classification with Temporal Consistency](https://arxiv.org/pdf/2505.16548), NeurIPS 2025 |
| Free word order and case markers | [Already studied for Korean](https://arxiv.org/html/2407.09184), COLM 2024. Missing case markers barely mattered, though shuffling did hurt inference |
| Korean number units (만, 억) | [A September 2026 preprint](https://arxiv.org/html/2609.25009) measures the general problem, and a simple converter solves the Korean part |

### Limits

- Labels come from a script and contain errors. Claude read samples; no one else checked them.
- Only speakers who explained themselves are counted. People who answer with one word may differ.
- Speakers’ names should be removed from any released test set.

## Architecture search from published limitations, 24 December 2026

The 예/아니 study above was not chosen. The search now starts from weaknesses stated in published papers. Three problems were tested and no new layer has passed yet. The third problem is still open and is the best one to continue.

| Problem | Published source | Quick result | Verdict |
| --- | --- | --- | --- |
| Same spelling, different Hanja (연패: 連霸 or 連敗) | [HanjaBridge](https://ojs.aaai.org/index.php/AAAI/article/view/40294), AAAI, says its method depends on dictionary coverage | Qwen3.5-4B chose the right Hanja in 23 of 26 real Wikipedia cases; 2B in 48 of 61 | Dropped: shrinks with model size, and the closest method is published |
| Typing errors inside a Korean syllable | [Lee and Lee](https://aclanthology.org/2026.emnlp-main.1659/), EMNLP 2026: “Developing methods that explicitly repair such representational distortions remains an important direction for future work.” | On 68 KoBEST COPA items, 2B fell from 88% to 71%. A word list plus a small model outside the network brought it back to 88% | Dropped: no new layer is needed |
| Who ranks above whom in a Korean conversation | [SCRIPTS](https://aclanthology.org/2026.acl-long.1074/), ACL 2026: language and culture features such as honorifics and kinship terms were the largest group (46%) of 30 GPT-4o errors examined in Korean | See below | Open, but the first layer form failed |

The third source is an error analysis, not the paper’s formal limitations section. That section names only language coverage, movie scripts and reasoning traces.

### Speaker rank: what was measured

The data are the Korean dialogues of SCRIPTS with a clear label: A above B, equal, or B above A. The labels were published with the paper. Its licence is CC BY-NC-ND 4.0, so it suits non-commercial evaluation, but changed copies cannot be released.

| Method | Accuracy | Dialogues |
| --- | --- | --- |
| Always “equal” | 43% | 412 |
| Qwen3.5-2B, untrained | 23% to 25%, because it nearly always picks the third option | 60 |
| Count polite endings per speaker | 64% | 412 |
| Ordinary trained head on 2B | 59% to 63% | 412 |
| Antisymmetric head, first form of the new layer | 48% to 52% | 412 |
| Ordinary head plus the ending counts | 68% to 69% | 412 |

An ordinary head does not beat a simple count of polite endings, so the model does not make full use of information that is in the text. Adding the counts gains 4 to 5 points over counts alone (95% intervals between 2 and 7). A new layer must therefore beat 69%, not the untrained model.

### Limits

- The typing test was told where the errors were, and the errors were made by a script.
- The 4B run on speaker rank covered 13 dialogues, too few to report.
- Results by layer were compared on the same 412 dialogues, so they are for screening only.

## Two more layer tests, 24 December 2026 (evening)

Both layers failed rules written before the run. Neither idea continues. The problem now also has to suit Jev: a choice, yes/no or score in one reading.

### Speaker rank, second and last form

Each sentence ending adds to speaker A’s score or subtracts for speaker B, so swapping the speakers flips the answer exactly. Frozen Qwen3.5-2B, 410 dialogues, features after layer 12.

| Method | Accuracy |
| --- | --- |
| New layer | 68.7% |
| Ordinary head plus polite-ending counts | 69.0% |
| Polite-ending counts alone | 65.3% |
| Ordinary head on the same sentence endings | 53.4% |

The rule required more than 69% and a clear lead over the head with counts. The layer matched that head without being given the counts. It also led the ordinary head on the same inputs by 15 points (95% interval 11 to 20), though that head was not tuned.

### Comments whose meaning depends on context

[KOCOH](https://aclanthology.org/2026.lrec-1.324/) (LREC 2026) reports that GPT-5 finds only 52% of context-dependent hateful Korean comments, against 84% for people. Its data set is marked CC BY-NC 4.0 on [Hugging Face](https://huggingface.co/datasets/E-Park/KOCOH), while its GitHub page still says the licence is to be decided.

The layer read only the change that comment and context cause together. The test used 600 items from 73 posts.

| Method | Balanced accuracy |
| --- | --- |
| New layer | 70.7% |
| Ordinary head, comment with context | 73.9% |
| Ordinary head, all four readings | 75.5% |
| Character patterns, no neural model | 64.0% |

**A flaw in the test set:** a head that sees only the context picks the hateful member of a same-comment pair 92% of the time. The altered contexts give the answer away, so scores on this set overstate how well a model combines comment and context.

### What the failures have in common

When the training examples resemble the test, an ordinary head or a simple rule matched or beat every new layer tried. The new layers did better in two narrower places: carrying double negation over to dialogue it had not seen (96.5% against 50%), and learning speaker rank from a few hundred dialogues. Correction, later the same evening: neither lead held up. See the next section.

## Back to how Jev decides: probabilities in Korean, 24 December 2026

Jev’s product is a probability from one reading. In Korean that probability is much less reliable than in English. The gap is confirmed on public data, but the first new mechanism failed and an ordinary head already closes part of the gap.

### The two earlier leads did not hold

- **Speaker rank with 32 to 128 examples:** the layer scored 59.7%, the best rival 65.9%. The 15-point lead reported above vanished once the ordinary head was tuned.
- **Double negation on real speech:** on 356 real National Assembly answers the layer scored 38%, a hand rule 84%. The 96.5% figure holds only for script-made dialogue.

Both layers are stopped.

### The published limitation

[Beyond the Final Layer](https://aclanthology.org/2026.emnlp-main.958/) (EMNLP 2026) finds that confidence is worse outside English. For LLaMA3 in Korean, the calibration error is 30.86% at the last layer and 14.76% at layer 29. The authors state that their fix “is post-hoc and requires a small per-language validation set”, and that “a per-instance scoring mechanism could further improve robustness for code-mixed inputs.”

### Test on public data

The same 1,002 questions in English ([MMLU](https://huggingface.co/datasets/cais/mmlu)) and Korean ([MMMLU](https://huggingface.co/datasets/openai/MMMLU)), both under the MIT licence, with Qwen3.5-2B. Methods learned from English questions only and were tested on Korean questions from other subjects. Calibration error is the average gap between stated confidence and actual accuracy. In English the untouched model had 58.6% accuracy and an error of 0.082.

| Method, scored on Korean | Accuracy | Log loss (lower is better) | Calibration error |
| --- | --- | --- | --- |
| Untouched model | 42.7% | 1.575 | 0.255 |
| Temperature set on English | 42.7% | 1.343 | 0.161 |
| New readout across layers | 44.8% | 1.377 | 0.163 |
| Ordinary head trained on English | 42.8% | 1.287 | 0.077 |
| Reference: temperature set with Korean labels | 42.7% | 1.231 | 0.047 |

The new readout was meant to discount layers that only repeat the current preference. Training switched that discount off, so the mechanism added nothing.

### What decides whether this continues

The ordinary head improved as English training questions rose from 125 to about 500: log loss went from 1.351 to 1.303 in a follow-up run. Training it on thousands of public English questions is the next check. If it reaches the Korean-label reference, no new architecture is needed and this idea stops. If a gap remains, that gap is the target.

### Limits

- One model size, one question format, and about 1,000 questions.
- MMLU may have been seen in training, and the Korean version is a translation.
- The follow-up runs were exploratory. A final claim needs questions not used here; about 10,000 remain.

## Deciding test on Korean probabilities, 24 December 2026

The problem passed its stop rule, but a one-number correction then solved it without Korean labels. **There is no case for a new architecture here.** The result could support a method paper instead.

### Results

The ordinary head was trained on 2,293 and 2,507 public English questions (two subject halves) and tested on the same 1,002 Korean questions.

| Method, scored on Korean | Uses Korean labels | Log loss | Calibration error |
| --- | --- | --- | --- |
| Untouched model | No | 1.558 | 0.252 |
| Temperature set on English | No | 1.329 | 0.153 |
| Ordinary head, thousands of English questions | No | 1.543 | 0.232 |
| **Temperature set with question pairs** | No | 1.229 | 0.042 |
| Reference: temperature set with Korean labels | Yes | 1.228 | 0.048 |

More English training made the ordinary head more overconfident in Korean, not less. That reverses the trend seen earlier with up to 500 questions.

The pair method gives the model the same unlabelled question in English and Korean. It then sets one number so that the Korean probabilities match the corrected English ones. It still needs English labels and a Korean translation of each question. The difference from the Korean-label reference is 0.002 (95% interval 0.000 to 0.004).

The pair method was tried after the planned test, on data already used for screening. It needs fresh questions, other public data sets and other models before any claim.

### Closest work found so far

- [Cross-lingual recalibration transfer](https://aclanthology.org/2026.latell-1.37/) (2026) moves an English temperature to other languages. That is the 0.153 row above.
- [Beyond the Final Layer](https://aclanthology.org/2026.emnlp-main.958/) (EMNLP 2026) uses labelled questions in each language.
- Two searches found no paper that sets the correction from unlabelled question pairs. Several related papers, including [Calibration Across Languages](https://arxiv.org/html/2311.08669v2) and [Test-Time Discriminative Distillation](https://aclanthology.org/2026.emnlp-main.96/), have not been read in full, so novelty is not established.

### What is still open in Korean

The correction fixes the probabilities, not the answers. On the same questions the model is right 58.4% of the time in English and 42.7% in Korean.

## Question-pair correction on new questions: did not pass, 24 December 2026

The method paper was chosen, so the correction was repeated on 1,000 Korean questions no model had read here before, under a rule written first. It failed: its lead over the simplest rival is too small to carry a paper.

| Method, Qwen3.5-2B on new Korean questions | Log loss | Calibration error |
| --- | --- | --- |
| Untouched model | 1.363 | 0.187 |
| Temperature set on English | 1.191 | 0.085 |
| Temperature set with question pairs | 1.166 | 0.062 |
| Reference: temperature set with Korean labels | 1.163 | 0.052 |

The rule asked for a log loss at least 0.03 lower than the English temperature, with the 95% interval below 0. The result was 0.026 lower, with an interval from 0.054 lower to 0.002 higher. The method still nearly matches Korean labels, but on these questions the plain English temperature is almost as good.

The rule says to stop when the main model fails, so the tests on other models and on Belebele were not completed. The Korean model from Kakao did not load in this software version.

### What has not been tried

The architecture tests since the double-negation study kept the language model frozen and added a small readout on top. A change inside the model, trained on public data on the RTX 5050, is still untested. The clearest target is accuracy: on the same 1,002 questions the model is right 58.4% of the time in English and 42.7% in Korean. Work on cross-language consistency is a crowded field, so the mechanism needs a novelty check before any training.

## Changing the inside of the model: first tests

**Source of the problem.** “From Representation to Choice: Tracing Decision Emergence Across Languages in LLMs” (Findings of ACL 2026, paper 2105) studies four-option MMMLU questions, Korean included. It says that “English-aligned steering provides only a partial correction for cross-lingual disparities” and leaves training-time interventions to future work.

All tests below use public MMLU/MMMLU pairs and no training. Each rule was written before its run.

| Test | Result | Decision |
| --- | --- | --- |
| Replace the Korean Gated DeltaNet memory with the memory from the same question in English | Recovers 0.054 of a 0.097 accuracy gap on Qwen3.5-2B (258 pairs) and 0.055 of 0.118 on 0.8B (238 pairs). Both intervals are only just above 0. Replacing the attention memory recovers as much. | Memory matters, but not more than attention |
| Correct the Korean memory after reading: size, spectrum, or a constant offset (0.8B, 271 pairs) | Log-loss gains of -0.003, 0.000 and -0.006, against 0.082 for the full English memory | Failed, dropped |
| Read a second time starting from the first read’s memory (0.8B, 212 pairs) | Korean log-loss gain -0.012, interval -0.043 to 0.019 | Failed, dropped |

**Reading.** The three corrections tried do not recover the loss, so it probably lies in what is written while the Korean text is read. These tests do not show whether training can reduce it.

**Already published.** A learned constant initial memory for Qwen3.5 (arXiv 2604.01168) and a constant state offset for state space models (arXiv 2503.03499). A linear map applied to the memory after reading is equivalent to changing the query and output projections, which LoRA can already do. A preprint on steering recurrent states (arXiv 2612.32584) could not be opened and still has to be read.

# Paper records

Each record gives title, authors, year, venue and DOI or official page, then objective and architecture, data, findings, limitations and an open question. **\[F\]** means the paper’s text was read, though some long papers were cut off. **\[A\]** means abstract or official page only. **\[M\]** means bibliographic metadata only, so no findings are reported. Limitations marked *authors* are stated in the paper; those marked *reviewer* are this review’s own judgement. Open questions are this review’s.

## 1. System One and dual-process AI

No reviewed paper on Jev itself was found in an indexed venue. The nearest formal publication is a [chapter from the University of Žilina](https://engineerxxi.ubb.edu.pl/fcp/eHFNIBD8dJBYXMwoXQH5hbEpmfHIGFBcNBi4oGgh0VWFeUxRUPBYvEkFWQQMOZm96Dzc1IikcFEpjZXQLC3QZ/_users/code_0DQNBBTkZMh4KLBYRAGomPA9qIDw/publikacje/2026/978836765259915.pdf) (DOI 10.53052/9788367652599.15), whose peer-review status is not stated.

| Paper | Objective and architecture | Data | Main findings | Limitations | Open question |
| --- | --- | --- | --- | --- | --- |
| [Fast, slow, and metacognitive thinking in AI](https://doi.org/10.1038/s44387-025-00027-5). Bergamaschi Ganapini, Campbell, Fabiano, Horesh, Lenchner, Loreggia, Mattei, Rossi, Srivastava, Venable. 2025. npj Artificial Intelligence 1:27. \[A\] | SOFAI: fast and slow solvers arbitrated by a metacognitive module | Navigation decisions in a constrained environment | Combining both modes gave better decisions with fewer resources than either alone | Reviewer: a multi-agent system on a toy domain, not a neural System One model | Can the arbitration signal come from the fast model’s own calibrated output? |

## 2. Non-autoregressive inference

| Paper | Objective and architecture | Data | Main findings | Limitations | Open question |
| --- | --- | --- | --- | --- | --- |
| [A Survey on Non-Autoregressive Generation for Neural Machine Translation and Beyond](https://doi.org/10.1109/TPAMI.2023.3277122). Xiao, Wu, Guo, Li, Zhang, Qin, Liu. 2023. IEEE TPAMI 45(10):11407-11427. \[M\] | Survey of non-autoregressive generation | Survey | Not read | Reviewer: covers parallel generation of sequences, not selection among given options | Do known remedies for output dependency transfer to several typed answers over one input? |
| [GLiNER: Generalist Model for Named Entity Recognition using Bidirectional Transformer](https://aclanthology.org/2024.naacl-long.300/). Zaratiana, Tomeh, Holat, Charnois. 2024. NAACL. DOI 10.18653/v1/2024.naacl-long.300. \[A\] | Bidirectional encoder that extracts any requested entity type in parallel | Zero-shot NER benchmarks | Beats ChatGPT and fine-tuned LLMs in zero-shot NER at much lower cost | Reviewer: extraction task; the abstract says nothing on calibration | Does label-conditioned encoding stay calibrated on unseen Korean label descriptions? |

## 3. Structured probabilistic decisions

| Paper | Objective and architecture | Data | Main findings | Limitations | Open question |
| --- | --- | --- | --- | --- | --- |
| [Large Language Models Are Not Robust Multiple Choice Selectors](https://mlanthology.org/iclr/2024/zheng2024iclr-large). Zheng, Zhou, Meng, Zhou, Huang. 2024. ICLR. \[A\] | PriDe: label-free inference-time removal of option-ID prior | 20 LLMs, three benchmarks | Selection bias comes mainly from priors on tokens such as “A” | Reviewer: post hoc and needs permuted samples | Is the bias different when option codes sit in Korean text? |
| [Set-LLM: A Permutation-Invariant LLM](https://proceedings.neurips.cc/paper_files/paper/2025/hash/5abdb0ae08d5a00fbdcdc187178276ac-Abstract-Conference.html). Egressy, Stühmer. 2025. NeurIPS. DOI 10.52202/085713-2105. \[A\] | New attention mask and set positional encoding for mixed text and sets | Not stated in the abstract | Proves invariance to option order; accuracy comparable or better, similar runtime | Reviewer: a mask does not reach recurrent layers in hybrid backbones | How should sets be written into a recurrent state? |
| [Surface Form Competition: Why the Highest Probability Answer Isn’t Always Right](https://aclanthology.org/2021.emnlp-main.564/). Holtzman, West, Shwartz, Choi, Zettlemoyer. 2021. EMNLP. DOI 10.18653/v1/2021.emnlp-main.564. \[A\] | Domain-conditional PMI scoring | Several multiple-choice sets; GPT-2 and GPT-3 | Paraphrases of one concept split probability mass; reweighting by prior helps | Reviewer: scores answer strings, not listed options | How large is the effect across Korean endings and speech levels? |
| [Enhancing Self-Consistency and Performance of Pre-Trained Language Models through Natural Language Inference](https://aclanthology.org/2022.emnlp-main.115/) (ConCoRD). Mitchell, Noh, Li, Armstrong, Agarwal, Liu, Finn, Manning. 2022. EMNLP. DOI 10.18653/v1/2022.emnlp-main.115. \[A\] | Factor graph over sampled answers, NLI compatibility, weighted MaxSAT | Closed-book QA and VQA | Better consistency and accuracy; +5 points for LXMERT on ConVQA | Reviewer: a separate NLI model and a discrete solver, so no calibrated probabilities in one pass | Can consistency be a differentiable layer that keeps probabilities calibrated? |
| [Deep neural networks for rank-consistent ordinal regression based on conditional probabilities](https://doi.org/10.1007/s10044-023-01181-9). Shi, Cao, Raschka. 2023. Pattern Analysis and Applications 26(3):941-955. \[M\] | Rank-consistent ordinal outputs from conditional probabilities | Not read | Not read | Reviewer: levels are fixed at training time, unlike request-defined Score rungs | How can ordinal consistency hold for rungs described in text? |
| [On the Difficulty of Translating Free-Order Case-Marking Languages](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00424/108198/On-the-Difficulty-of-Translating-Free-Order-Case). Bisazza, Üstün, Sportel (author list recalled, not shown on the page read). 2021. TACL. DOI 10.1162/tacl\_a\_00424. \[F\] | Tests whether word-order freedom and case marking hurt NMT | Synthetic English variants, 10K to 1.9M pairs | Free order costs little with ample data; with 10K to 100K pairs it hurts clearly | Authors: synthetic variants, short challenge sentences, mostly French targets | Does the low-data penalty appear when fine-tuning small Korean decision models? |
| [Where is the signal in tokenization space?](https://aclanthology.org/2024.emnlp-main.230.pdf) Geh, Zhang, Ahmed, Wang, Van den Broeck. 2024. EMNLP, pp. 3966-3979. \[F\] | Marginalises over all tokenizations of a string | HellaSwag, SocialIQA, OpenBookQA | Exact marginal is #P-hard; mixing in non-canonical tokenizations gained about 1.5 to 2.2 points | Authors: many extra model calls, small models only | Can invariance to segmentation be built into one forward pass? |

## 4. Korean language models and benchmarks

| Paper | Objective and architecture | Data | Main findings | Limitations | Open question |
| --- | --- | --- | --- | --- | --- |
| [What Changes Can Large-scale Language Models Bring? Intensive Study on HyperCLOVA](https://aclanthology.org/2021.emnlp-main.274): Billions-scale Korean Generative Pretrained Transformers. Kim, Kim, Lee, Lee, Kwak and 32 others (NAVER). 2021. EMNLP. DOI 10.18653/v1/2021.emnlp-main.274. \[A\] | 82B Korean GPT with Korean-specific tokenization | 560B Korean-centric tokens | Best zero-shot and few-shot Korean results at the time | Reviewer: closed weights; no calibration in the abstract | How does tokenization affect confidence, not only accuracy? |
| [KLUE: Korean Language Understanding Evaluation](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/98dce83da57b0395e163467c9dae521b-Abstract-round2.html). Park, Moon, Kim, Cho, Han and others. 2021. NeurIPS Datasets and Benchmarks. \[A\] | Eight-task benchmark; KLUE-BERT and KLUE-RoBERTa encoders | Eight Korean NLU tasks | KLUE-RoBERTa-large beat multilingual and earlier Korean models | Reviewer: fixed label sets and accuracy-type metrics | Are KLUE-trained models calibrated when label sets change? |
| [KoBEST: Korean Balanced Evaluation of Significant Tasks](https://aclanthology.org/2022.coling-1.325/). Jang, Kim, Kwon, Davis. 2022. COLING, pp. 3697-3708. \[A\] | Five expert-designed tasks | Human-annotated Korean | Baselines and human scores | Reviewer: used for training by several Korean decision models, so contamination is likely | What stays unseen for a Korean decision model? |
| [Break it Down into BTS: Basic, Tiniest Subword Units for Korean](https://aclanthology.org/2022.emnlp-main.472/). Kim, Park, Choi, Jeon, Kang, Lee. 2022. EMNLP. DOI 10.18653/v1/2022.emnlp-main.472. \[A\] | Embeddings from stroke-level Hangeul units | Intrinsic and extrinsic tasks | +11.8% on word analogy over the prior best | Reviewer: static embeddings | Do sub-jamo units matter inside contextual decision models? |
| [KOMBO: Korean Character Representations Based on the Combination Rules of Subcharacters](https://aclanthology.org/2024.findings-acl.302/). Kim, Park, Kim, Lee. 2024. Findings of ACL. DOI 10.18653/v1/2024.findings-acl.302. \[A\] | Pre-trained model with Hangeul-rule character composition | Five Korean NLU tasks | +2.11% on average over the best Korean model | Reviewer: needs its own pre-training; accuracy only | Does composition change calibration? |
| [KRongBERT: Enhanced factorization-based morphological approach for the Korean pretrained language model](https://www.sciencedirect.com/science/article/pii/S0306457325000147). Yu, Cho, Park, Kim. 2025. Information Processing and Management 62(3):104072. DOI 10.1016/j.ipm.2025.104072. \[M\] | Factorization-based morphological approach for a Korean pretrained model | Not read | Not read | The article page could not be opened. Read it in full, as it is the closest journal precedent for a Korean-specific architecture | Same question as KOMBO |
| [KMMLU: Measuring Massive Multitask Language Understanding in Korean](https://aclanthology.org/2025.naacl-long.206/). Son, Lee, Kim, Kim, Muennighoff, Choi, Park, Yoo, Biderman. 2025. NAACL. DOI 10.18653/v1/2025.naacl-long.206. \[A\] | Exam benchmark | 35,030 questions, 45 subjects | Models at release scored below 60%; about a fifth need Korean cultural knowledge | Errors later found in the questions (see KMMLU-Redux) | How calibrated are small models on the cultural fifth? |
| [From KMMLU-Redux to Pro: A Professional Korean Benchmark Suite for LLM Evaluation](https://aclanthology.org/2025.findings-emnlp.1038). Hong, Kim, Son, Kim, Hong, Lee (LG AI Research). 2025. Findings of EMNLP. DOI 10.18653/v1/2025.findings-emnlp.1038. \[A\] | Cleaned KMMLU plus licensure exams | National qualification and licensure exams | Erroneous questions removed; professional knowledge covered | Reviewer: accuracy focus | A natural out-of-domain set for calibration |
| [CLIcK: A Benchmark Dataset of Cultural and Linguistic Intelligence in Korean](https://aclanthology.org/2024.lrec-main.296/). Kim, Suk, Oh, Yoo, Thorne, Oh. 2024. LREC-COLING, pp. 3335-3346. \[A\] | Culture and language QA | 1,995 pairs, eleven categories, 13 models | Performance varies by category | Reviewer: small, so wide intervals | Do errors concentrate in grammar or culture? |
| [SQuARe: A Large-Scale Dataset of Sensitive Questions and Acceptable Responses Created through Human-Machine Collaboration](https://aclanthology.org/2023.acl-long.370/). Lee, Hong, Park, Kim, Cha, Choi, Kim, Kim, Lee, Lim, Oh, Park, Ha. 2023. ACL. DOI 10.18653/v1/2023.acl-long.370. \[A\] | Safety data built with HyperCLOVA and humans in the loop | 49k questions, 42k acceptable and 46k non-acceptable responses | Improves acceptable-response generation | Reviewer: acceptability is partly subjective | Suits decisions where annotators disagree |
| [Thunder-KoNUBench: A Corpus-Aligned Benchmark for Korean Negation Understanding](https://aclanthology.org/2026.findings-acl.324/). Jung, So, Lee, Kim, Ahn, Lee. 2026. Findings of ACL. DOI 10.18653/v1/2026.findings-acl.324. \[A\] | Sentence-level negation benchmark | 47 LLMs | Performance drops under negation; fine-tuning on it helps | Reviewer: proposes data, not a mechanism | Can an architecture represent negation rather than memorise it? |
| [Making Sense of Korean Sentences: A Comprehensive Evaluation of LLMs through KoSEnd Dataset](https://aclanthology.org/2025.acl-srw.29/). Yu, Kim, Yun, Kim. 2025. ACL Student Research Workshop. DOI 10.18653/v1/2025.acl-srw.29. \[A\] | Tests sentence-ending knowledge | 3,000 sentences, 15 ending forms each, 11 LLMs | Telling models an ending may be missing improved results | Reviewer: workshop paper on naturalness judgements | Do endings change decision probability when they should? |
| [Quantifying and Mitigating Korean Jamo-Level Typographical Vulnerabilities in Large Language Models](https://aclanthology.org/2026.emnlp-main.1659/). Lee, Lee. 2026. EMNLP. DOI 10.18653/2026.emnlp-main.1659. \[A\] | Five jamo perturbations; a probe triggers chain-of-thought | KMMLU, four models | Accuracy falls with typo intensity; larger models are not more robust | Reviewer: the remedy generates text, so it breaks the single-pass setting | Can robustness to broken tokenization come from the architecture? |
| [Han2Han: Efficient Language-Specific Character Representation](https://aclanthology.org/2026.findings-emnlp.2146.pdf) through Script-Aware Pre-Training for Historical Text Analysis. Adams, Jo, Kim. 2026. Findings of EMNLP, pp. 45857-45876. \[F\] | 169M encoder-decoder with jamo and character fusion | About 35B tokens, including 1.74B from newspapers | Macro F1 of 76.0 against 54.3 on dating historical text; **sub-character embeddings showed no separable effect** | Authors: weaker on general NLU | When does jamo input help at all? |
| [KBS: A Korean Benchmark Suite for Foundation Model Evaluation](https://aclanthology.org/2026.aacl-long.198.pdf). So, Kim, Jung, Lee, Kim, Park and others. 2026. IJCNLP-AACL, pp. 4388-4413. \[F\] | Seven reviewed subsets | 9,396 items | Raw machine-translated ARC scored 2.35 to 6.91 points lower than reviewed items | Authors: single-run greedy decoding; contamination not ruled out | Translated Korean test sets understate models, so avoid them |

## 5. Korean-English and multilingual models

| Paper | Objective and architecture | Data | Main findings | Limitations | Open question |
| --- | --- | --- | --- | --- | --- |
| [Optimizing Language Augmentation for Multilingual Large Language Models: A Case Study on Korean](https://aclanthology.org/2024.lrec-main.1095/). Choi, Jeong, Park, Won, Lim, Kim, Kang, Yoon, Park, Lee, Lee, Hahm, Kim, Lim. 2024. LREC-COLING, pp. 12514-12526. \[A\] | Bllossom: Llama 2 with vocabulary expansion, bilingual pre-training and instruction tuning | Eight Korean tasks | Better than earlier Korean monolingual models in qualitative analysis | Reviewer: vocabulary expansion changes token counts, but no calibration effect is reported in the abstract | Does vocabulary expansion shift confidence between Korean and English? |
| [Pushing on Multilingual Reasoning Models with Language-Mixed Chain-of-Thought](https://proceedings.iclr.cc/paper_files/paper/2026/file/804b5e300c9ed4e3ea3b073f186f4adc-Paper-Conference.pdf). Son, Yang, Patel, Agarwal, Ko, Lim, Panda, Kim, Drolia, Choi, Lee, Yu. 2026. ICLR. \[F\] | Reasoning in English with Korean key terms kept; includes Kanana and A.X bases | 5.79M Korean prompts, 260k high-yield subset | +18.6 points on average across nine models | Authors: possible overfitting to progress benchmarks; Korean only | A System 2 reference point, not a single-pass model |

## 6. Gated DeltaNet and hybrid attention

| Paper | Objective and architecture | Data | Main findings | Limitations | Open question |
| --- | --- | --- | --- | --- | --- |
| [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://proceedings.neurips.cc/paper_files/paper/2024/file/d13a3eae72366e61dfdc7eea82eeb685-Paper-Conference.pdf). Yang, Wang, Zhang, Shen, Kim. 2024. NeurIPS. \[F\] | DeltaNet: recurrent matrix memory edited by S = S(I − βkkᵀ) + βvkᵀ | 1.3B model, 100B tokens | Beats Mamba and GLA on several tasks; hybrids beat the Transformer baseline | Authors: state size tied to head dimension; weak length generalization | The rule is sequential, so what happens to inputs with no natural order? |
| [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4904fad153f6434a7bcf04465d4be2cc-Abstract-Conference.html). Yang, Kautz, Hatamizadeh. 2025. ICLR, pp. 29687-29707. \[A\] | Adds a gate that erases quickly to the delta rule’s targeted edits | Language modelling, retrieval, long context | Beats Mamba2 and DeltaNet; hybrids improve further | Reviewer: the gate acts per token, so memory depends on tokenization | Can decay follow content instead of token count? |

## 7. Mixture of Experts and conditional computation

| Paper | Objective and architecture | Data | Main findings | Limitations | Open question |
| --- | --- | --- | --- | --- | --- |
| [A Survey on Mixture of Experts in Large Language Models](https://doi.org/10.1109/TKDE.2025.3554028). Cai, Jiang, Wang, Tang, Kim, Huang. 2025. IEEE TKDE. \[M\] | Survey | Survey | Not read | Reviewer: not specific to Korean or to small models | Is routing useful under 1B parameters? |
| [Dynamic Neural Networks: A Survey](https://doi.org/10.1109/TPAMI.2021.3117837). Han, Huang, Song, Yang, Wang, Wang. 2022. IEEE TPAMI 44(11):7436-7456. \[M\] | Survey of input-adaptive networks | Survey | Not read | Reviewer: predates decision models | Which adaptive schemes keep probabilities valid? |
| [Memory Augmented Language Models through Mixture of Word Experts](https://aclanthology.org/2024.naacl-long.249.pdf). Nogueira dos Santos, Lee-Thorp, Noble, Chang, Uthus. 2024. NAACL, pp. 4425-4438. \[F\] | Routes tokens to word-specific experts by a fixed vocabulary | English tasks, mainly TriviaQA | A sparse memory helps knowledge tasks; the 16 most frequent tokens are not routed | Authors: English only, encoder-decoder only | Does routing by grammatical function work for an agglutinative language? |

## 8. Probability calibration

| Paper | Objective and architecture | Data | Main findings | Limitations | Open question |
| --- | --- | --- | --- | --- | --- |
| [Revisiting the Calibration of Modern Neural Networks](https://neurips.cc/virtual/2021/poster/27728). Minderer, Djolonga, Romijnders, Hubis, Zhai, Houlsby, Tran, Lucic. 2021. NeurIPS. \[A\] | Compares calibration across image architectures | Image classification | Recent non-convolutional models are among the best calibrated; architecture matters | Reviewer: vision only | Do recurrent and attention layers differ in calibration on text? |
| [On the Calibration of Massively Multilingual Language Models](https://aclanthology.org/2022.emnlp-main.290/). Ahuja, Sitaram, Dandapat, Choudhury. 2022. EMNLP. DOI 10.18653/v1/2022.emnlp-main.290. \[A\] | Measures zero-shot cross-lingual calibration | Multilingual classification | Worst for low-resource languages and those far from English; temperature scaling and label smoothing help | Reviewer: describes the gap without isolating tokenization | How much of the gap comes from segmentation? |
| [Classifier calibration: a survey on how to assess and improve predicted class probabilities](https://doi.org/10.1007/s10994-023-06336-7). Silva Filho, Song, Perello-Nieto, Santos-Rodriguez, Kull, Flach. 2023. Machine Learning 112(9):3211-3260. Open access. \[A\] | Survey of scoring rules, metrics and post hoc methods | Survey | A reference for metric choice | Reviewer: predates request-defined label sets | How should calibration be measured when every request has new options? |
| [Beyond the Final Layer: Intermediate Representations for Better Multilingual Calibration in Large Language Models](https://aclanthology.org/2026.emnlp-main.958/). Zhou, Zhang, Hu, Li, Collier, Vulić, Korhonen. 2026. EMNLP. DOI 10.18653/2026.emnlp-main.958. \[A\] | LACE: a language-aware ensemble of layers, training-free | Eight model families, over 100 languages | LLaMA3 calibration error is 23.1% on non-English and 4.6% on English; late-intermediate layers are better | Reviewer: whether the pattern holds in hybrid backbones is not stated | Rules out “pick a better layer for Korean” as a new idea |
| [Investigating the Multilingual Calibration Effects of Language Model Instruction Tuning](https://aclanthology.org/2026.eacl-short.1/). Huang, Lu, Zeng, Iwasawa, Matsuo, Chandar, Marrese-Taylor, Li. 2026. EACL. DOI 10.18653/v1/2026.eacl-short.1. \[A\] | Effect of instruction tuning on calibration | Benchmarks in 29 and 42 languages | Confidence rises without matching accuracy; label smoothing helps | Reviewer: generative LLMs | Use label smoothing as a baseline |
| [Is Overconfidence Language-Specific?](https://aclanthology.org/2026.latell-1.37/) Gupta, Mitkov. 2026. LaTeLL, pp. 361-369. \[A\] | Recalibration transfer across languages | Global-MMLU, Belebele, 42 languages, two 7-8B models | An English temperature transfers fairly well to high- and mid-resource languages | Reviewer: small venue; multiple choice only | A simple transferred temperature may already fix Korean, so it is a required baseline |
| [When Calibration Rankings Reverse: Accuracy-Controlled Evaluation for Fair Comparison of LLMs](https://aclanthology.org/2026.emnlp-main.1144/). Yang, Zhang, Yang, Li, Collier, Yang. 2026. EMNLP, pp. 26206-26231. \[A\] | ACE: compares calibration at controlled accuracy | Several benchmarks and model families | Many calibration advantages shrink or reverse once accuracy is controlled | Reviewer: evaluation method only | A reviewer can now demand this control |

## 9. Selective prediction and uncertainty

| Paper | Objective and architecture | Data | Main findings | Limitations | Open question |
| --- | --- | --- | --- | --- | --- |
| [Towards Anytime Classification in Early-Exit Architectures by Enforcing Conditional Monotonicity](https://proceedings.neurips.cc/paper_files/paper/2023/hash/af2d9fb5bcee19ef2dfa70d843520c97-Abstract-Conference.html). Jazbec, Allingham, Zhang, Nalisnick. 2023. NeurIPS. DOI 10.52202/075280-2448. \[A\] | Post hoc product of experts over exits | Image classification | Quality rises steadily with depth at competitive accuracy | Reviewer: monotone confidence is not the same as calibrated confidence | Can every exit be calibrated by one training condition? |
| [Fast yet Safe: Early-Exiting with Risk Control](https://proceedings.neurips.cc/paper_files/paper/2024/file/ea5a63f7ddb82e58623693fd1f4933f7-Paper-Conference.pdf). Jazbec, Timans, Hadzi Veljkovic, Sakmann, Zhang, Naesseth, Nalisnick. 2024. NeurIPS. \[F\] | Tunes exit thresholds with conformal risk control | Vision, language and diffusion tasks | About 46% to 61% of layers saved on ImageNet at a 5% gap | Authors: one shared threshold, i.i.d. data, marginal guarantees | Can the guarantee hold for each exit? |
| [Machine learning with a reject option: a survey](https://doi.org/10.1007/s10994-024-06534-x). Hendrickx, Perini, Van der Plas, Meert, Davis. 2024. Machine Learning 113(5):3073-3110. \[M\] | Survey of rejection | Survey | Not read | Reviewer: general machine learning | How should rejection work with several linked questions? |
| [Detecting hallucinations in large language models using semantic entropy](https://doi.org/10.1038/s41586-024-07421-0). Farquhar, Kossen, Kuhn, Gal. 2024. Nature 630:625-630. Open access. \[A\] | Entropy over meanings instead of strings | Free-form generation | Detects confabulations on unseen tasks | Reviewer: needs several samples, so it is not single-pass | Can meaning-level uncertainty be read in one pass? |
| [Know Your Limits: A Survey of Abstention in Large Language Models](https://aclanthology.org/2025.tacl-1.26/). Wen, Yao, Feng, Xu, Tsvetkov, Howe, Wang. 2025. TACL 13:529-556. DOI 10.1162/tacl\_a\_00754. \[A\] | Survey by query, model and human values | Survey | Frames abstention methods and metrics | Reviewer: centred on generative LLMs | Is abstention a general ability across tasks? |

## 10. Lightweight architectures

| Paper | Objective and architecture | Data | Main findings | Limitations | Open question |
| --- | --- | --- | --- | --- | --- |
| [Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference](https://aclanthology.org/2025.acl-long.127/) (ModernBERT). Warner, Chaffin, Clavié, Weller, Hallström, Taghadouini, Gallagher, Biswas, Ladhak, Aarsen, Adams, Howard, Poli. 2025. ACL. DOI 10.18653/v1/2025.acl-long.127. \[A\] | Modernised encoder with 8,192-token context | 2T training tokens | Strong classification and retrieval; runs on common GPUs | Reviewer: trained mainly for English and code | A fair small baseline needs a Korean or multilingual equivalent |

## 11. Negation, closest to the repository’s current head

| Paper | Objective and architecture | Data | Main findings | Limitations | Open question |
| --- | --- | --- | --- | --- | --- |
| [Negation Scope Refinement via Boundary Shift Loss](https://aclanthology.org/2023.findings-acl.379/) (R-BSL). Wu, Sun. 2023. Findings of ACL. DOI 10.18653/v1/2023.findings-acl.379. \[A\] | Boundary-shift loss for scope edges | Several negation-scope benchmarks | Best reported results at the time | Reviewer: finds scope but does not compose it into a decision | How should detected scope change a probability? |
| [Fine-grained biomedical knowledge negation detection via contrastive learning](https://doi.org/10.1016/j.knosys.2023.110575) (cited in the repository as CL-GSAN). Zhu, Xiang, Chen, Qin, Hu, Zhang. 2023. Knowledge-Based Systems 272:110575. \[M\] | Contrastive learning for negation detection | Biomedical text, by title | Not read | Read in full before claiming a difference | Same as R-BSL |
| [Polarity inversion operators in PLM](https://aclanthology.org/2025.conll-1.20.pdf). Kletz, Amsili, Candito. 2025. CoNLL, pp. 312-322. \[F\] | Learned MLPs that flip a verb embedding between affirmative and negated | About 11,700 English minimal pairs, BERT-large | Generalise to unseen verbs, but **are not involutions**: applying the operator twice does not return the original | Authors: one English model | Can an operator be an involution by construction? |

## Reviewed work from the four Korean companies

- **NAVER:** HyperCLOVA (EMNLP 2021) and SQuARe (ACL 2023, built with HyperCLOVA).
- **LG AI Research:** KMMLU-Redux and Pro (Findings of EMNLP 2025). No reviewed paper on the EXAONE architecture was found.
- **Kakao:** no reviewed paper on the Kanana architecture was found. [Kanana](https://arxiv.org/pdf/2502.18934) is an arXiv report.
- **SK Telecom:** no reviewed paper on the A.X architecture was found. [A.X K1](https://arxiv.org/pdf/2601.09200) and [A.X K2](https://arxiv.org/pdf/2608.30181) are arXiv reports.

The searches behind this list were short, so treat it as a starting point rather than a complete publication record.
