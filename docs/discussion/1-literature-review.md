# Jev, System One and Korean AI: literature review and research gaps

Dec 24, 2026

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
