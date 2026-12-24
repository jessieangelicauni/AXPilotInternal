# Experiment plan for a Korean Jev-style decision model

Dec 24, 2026

The whole study should take about 39 hours on the RTX 5050, 24 of them training, which leaves about 9 hours in reserve under the two-day limit. That is a calculation, and the first hour on the laptop has to confirm it.

The paper should make one claim: on the same backbone, labels and parameter budget, the new memory rule beats the same model with only that rule removed. Beating Xevn or a Korean encoder is supporting evidence, because those models also differ in size and training data.

## Claim and pass/fail rules

Write these rules down, with a date and a commit hash, before any test set is opened.

1. **Primary result.** On Korean text whose words are split into different tokens, the candidate has lower log loss than its nearest control on Qwen3.5-0.8B. The score averages four test sets equally, after temperature scaling. The 95% interval over five seeds excludes zero.
2. **Guardrail.** On normally split text, average accuracy is not worse by more than 1.5 points, judged by the lower end of the interval.
3. **Beats augmentation.** The candidate also beats the control trained on randomly re-split words. Otherwise a data trick does the same job.
4. **Replication.** Qwen3.5-2B shows the same direction over three seeds. Three seeds support a replication, not a second independent confirmation.
5. **Stop rule.** Drop the idea if the no-training test shows no extra sensitivity in the recurrent layers.

The replication rule comes from your own repository. [Q1\_RESEARCH\_ASSESSMENT.md](https://github.com/jessieangelicauni/AXPilotInternal/blob/main/docs/Q1_RESEARCH_ASSESSMENT.md) records two pilots, on premise style and premise removal, whose effect pointed in opposite directions on Qwen3-0.6B and KLUE-RoBERTa.

## Essential and optional experiments

Everything in this table fits the two-day limit. The numbers of runs assume the segmentation-consistent memory.

| Essential experiment | Runs | Question it answers |
| --- | --- | --- |
| No-training stop test | None | Is the problem real? |
| Candidate against its nearest control, 0.8B | 2 arms, 5 seeds | Does the mechanism itself help? |
| Control trained on randomly re-split words, 0.8B | 5 seeds | Would data augmentation do the same? |
| Candidate with scrambled word boundaries, 0.8B | 3 seeds | Do real Korean word boundaries matter? |
| Candidate against control, 2B | 2 arms, 3 seeds | Does it repeat at another size? |
| Attention-only Qwen3-0.6B | 3 seeds | Is the weakness specific to recurrent layers? |
| Fully fine-tuned Korean encoder | 3 seeds | Is the whole setup behind an ordinary classifier? |
| Unseen task families, 0.8B | Evaluation only | Does it generalise beyond the training tasks? |
| Calibration, statistics and efficiency | Reuse saved predictions, plus timing | Are the probabilities usable, and at what cost? |

The remaining experiments are optional, and none is in the time budget. Add one only if time is left and the stated condition applies.

- **New native-Korean test items:** needed if the claim names a feature such as negation scope or honorifics. Re-splitting tokens leaves the characters unchanged, so the main claim here does not need them.
- **Cross-lingual training runs:** needed if the title says bilingual. The paired Belebele test in both languages is already included.
- **Linear, MLP and pooling heads:** needed only if the contribution is a decision head.
- **Width, training-size and held-out-genre studies:** useful answers to a reviewer’s follow-up.
- **Xevn-4B and other 4B models, 4-bit:** inference only, as reference points.
- **Live Jev API, KMMLU and quantisation:** leave out of the first paper.

## Data and independent test sets

Two familiar test sets are no longer clean for this project. Earlier pilots in the repository read all 397 SentiNeg test items. They also read KLUE-NLI rows covering 750 of its 1,000 test premises. Use both for diagnosis only, or report the 250 untouched KLUE-NLI premises separately.

The last column is the smallest accuracy gain each set can detect with 80% power at the 5% level. It assumes the two models disagree in correctness on 10% of items; replace that with the rate measured in the pilot.

| Test set | Items | Role | Smallest detectable gain (points) |
| --- | --- | --- | --- |
| YNAT topic, fixed sample of the 9,107 KLUE dev items | 2,000 | Primary, trained family | 2.0 |
| KoBEST BoolQ | 1,404 | Primary, trained family | 2.4 |
| KoBEST WiC | 1,260 | Primary, trained family | 2.5 |
| KoBEST COPA | 1,000 | Primary, trained family | 2.8 |
| **Average of the four** | 5,664 | **Primary endpoint** | **1.2** |
| CLIcK | 1,995 | Unseen family | 2.0 |
| HAE-RAE Bench | 1,538 | Unseen family | 2.3 |
| Thunder-KoNUBench | 1,284 | Unseen family, negation | 2.5 |
| Belebele, Korean | 900 | Unseen family, paired with English | 2.9 |
| KoBEST HellaSwag | 500 | Unseen family | 4.0 |
| KLUE-NLI, untouched premises | 750 | Secondary, 3 items per premise | 3.8 |
| KLUE-STS | 519 | Secondary, ordered score | 3.9 |
| SentiNeg | 397 | Diagnosis only, already read | 4.4 |

These figures cover item sampling only; seed variation makes them larger. The KLUE-NLI row also assumes a correlation of 0.2 between items that share a premise.

**Splits.** Divide each official training set into training, selection and calibration parts by source group, so no premise, passage or article crosses parts. KLUE publishes only train and dev, so call the dev set “public dev used as test”.

**Leakage checks.** Remove exact and near duplicates between training and every test set, and publish the removed IDs. State that contamination of the backbone’s pretraining cannot be ruled out for any public benchmark.

**New Korean items, if the claim needs them.** Write about 1,000 items as minimal pairs: one version changes the fact, the other changes only the wording. Three native speakers label each item before any model sees it, and the paper reports their agreement. No earlier project result can replace this step, because the style pilot’s 72 pairs were never checked by native speakers.

## Baselines

Only the same-backbone controls can support the main claim, because only they share the candidate’s data and training budget. The two-day budget covers those controls, one Korean encoder and the attention-only Qwen3-0.6B. The other rows are optional reference points.

| Group | Baseline | How to run it | Caution |
| --- | --- | --- | --- |
| Same backbone | Linear, matched-size MLP, attention pooling, candidate without the mechanism | Identical features, labels, tuning budget and seeds | Count parameters and report them |
| Same backbone | Answer-letter readout with LoRA, as in [system-one](https://github.com/mpuig/system-one) | Reimplement in PyTorch and train on the Korean data | The original is Apple MLX only, so describe it as a reimplementation |
| Korean encoder | KLUE-RoBERTa-base and [A.X-Encoder-base](https://huggingface.co/skt/A.X-Encoder-base) | Full fine-tuning | KoELECTRA is an optional older third |
| Multilingual | [mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-small), 307M parameters | Full fine-tuning | Needed for the Korean-English tests |
| Structured decision | One yes/no score per option, then normalise; ordered-threshold head for scores | Same backbone and labels | Costs one pass per option when options are scored separately |
| Jev-style, Korean | [KoJev-v0](https://huggingface.co/nomadamas/kojev-v0), 0.1B encoder | Released weights, and retrained on the same data | Its card reports near-chance zero-shot KoBEST results |
| Jev-style, Korean | [Xevn-4B](https://huggingface.co/quevirus/Xevn-4B), 4-bit | Inference only | Training data is not disclosed, so overlap with tests is unknown |
| Jev-style, Korean | [hdatf-Decision-4B-ko](https://huggingface.co/Hdatf/hdatf-Decision-4B-ko-v1), 4-bit | Inference only | Trained partly on KLUE and KoBEST; compare on unseen families only |

Three more systems belong in related work but need not be run. [K-Decision-9B-v2](https://huggingface.co/ONYULTEA/K-Decision-9B-v2) was trained on a 24 GB GPU. [Kanana-2-v-decide](https://www.kakaocorp.com/page/detail/12193) from Kakao is built on a 3B multimodal model, and its announcement gives rankings without scores. Jev itself is closed.

## Training and validation on the RTX 5050

The laptop can train a small head or LoRA on a 0.6B model and fully fine-tune a 0.1B encoder. Lenovo lists the LOQ Essential 15IRX11 with [8 GB of video memory, a 65 W GPU limit and up to 16 GB of RAM](https://psref.lenovo.com/syspool/Sys/PDF/LOQ/LOQ_Essential_15IRX11/LOQ_Essential_15IRX11_Spec.pdf). Check your exact model.

| Setup | Memory before activations (estimate) | Fits 8 GB? |
| --- | --- | --- |
| Head on frozen Qwen3-0.6B, 16-bit backbone | About 1.2 GB | Yes |
| LoRA on Qwen3-0.6B | About 1.3 GB | Yes |
| Full fine-tuning, 0.11B encoder | About 1.8 GB | Yes |
| Full fine-tuning, mmBERT-base 307M | About 4.9 GB | Tight; small batches and checkpointing |
| Full fine-tuning, Qwen3-0.6B, 32-bit | About 9.6 GB | No |
| 4B decision model, 4-bit, inference | About 2.4 to 2.8 GB | Yes |
| 4B decision model, 16-bit | About 8.4 GB | No |

The training rows count weights, gradients and two AdamW states at 32-bit. None of these has been measured on your laptop.

### Time budget

The two-day limit is read here as the total for the study, not for one run. Each full run uses 6,000 training items, two passes and about 128 tokens per item.

| Work | Hours |
| --- | --- |
| Tuning: 3 arms, 3 learning rates, quarter-length runs | 1.4 |
| 0.8B: 3 arms with 5 seeds, scrambled arm with 3 | 11.0 |
| 2B: 2 arms with 3 seeds | 9.6 |
| Attention-only 0.6B, 3 seeds | 1.6 |
| Korean encoder, 3 seeds | 0.6 |
| **Training total** | **24.1** |
| Primary tests, normal and re-split text, every run | 10.5 |
| Unseen families, 0.8B, 2 arms with 3 seeds | 1.2 |
| Speed check, stop test and latency (allowance) | 3.0 |
| **Study total** | **38.8** |

The hours assume the laptop sustains 1.5 trillion operations per second, about a fifth of its theoretical 32-bit speed at 1.5 GHz. The operation counts were computed from the Qwen3.5 layer code with LoRA: 2.14 billion per training token at 0.8B and 5.63 billion at 2B. The speed itself is an assumption.

**Measure speed first.** Spend the first hour on the real training loop, then choose one row before any result is seen:

| Sustained speed (trillion operations per second) | Plan |
| --- | --- |
| 1.2 or more | Run the plan as written; at 1.2 it takes 47.7 hours |
| 1.0 to 1.2 | Use 4,000 training items for every arm; at 1.0 it takes 44.6 hours |
| Below 1.0 | Also drop the 2B replication, and list the single model size as a limitation |

Never cut seeds or training items for one arm only.

**Memory.** At 8 sequences of 128 tokens, the 0.8B model needs about 5.6 GiB for weights and stored activations, so it should fit without checkpointing. At 256 tokens, halve the batch. The 2B model needs 4 sequences of 128 tokens, about 5.9 GiB. Use gradient accumulation to give every arm the same effective batch. These figures exclude the driver and the display.

**No custom GPU code is needed.** The Transformers library includes a plain PyTorch version of the recurrent layer that works in blocks of 64 tokens. The decay enters it as one number per token and head, so a per-word budget can be applied before the call.

### Order of work

1. **Speed check and stop test.** Use training and selection data only.
2. **Tune.** Give the candidate, the control and the augmentation arm the same three learning rates, and choose by selection log loss. Tuning matters: in your screening, moving the adapter’s learning rate from 0.001 to 0.0001 raised KLUE-NLI selection accuracy from 39.65% to 58.83%.
3. **Seal.** Commit the chosen settings, test-set hashes, metrics and pass rules.
4. **Confirm.** Train with new seeds, fit temperature on calibration data only, then open each test set once.

## Ablations

Each ablation removes or breaks one thing and keeps parameter count and supervision fixed. The first two are in the time budget; the others are optional.

- **Remove** the mechanism and keep everything else. This is the primary control.
- **Scramble** it: keep its size and total weight, but make it act on the wrong tokens or options.
- **Replace** it with a matched-size MLP.
- **Supervision only:** give the control the same extra labels, if the mechanism uses any.
- **Size:** test three widths, to show the gain is not a capacity effect.
- **Training data:** use 10%, 25%, 50% and 100% of the training set. This one is optional.

## Cross-lingual evaluation

Use parallel test items, so a Korean-English difference cannot come from different questions. Only one test is in the time budget: Korean-trained models on Belebele, which has the same 900 questions in both languages.

The other training settings below are optional. For those, KorNLI’s 5,010 test items are post-edited translations of English XNLI. Exclude the 750 premises already read in your calibration pilot.

| Train on | Test on | Shows |
| --- | --- | --- |
| Korean | Korean | Reference |
| English | Korean | Transfer into Korean |
| Korean | English | Whether Korean adaptation is Korean-specific |
| Korean + English, same total size | Both | Whether mixing helps or dilutes |
| Korean | Korean text with English options | Robustness to mixed-language input |

Report the paired Korean-minus-English gap per item. Also report tokens per item, because Korean text often uses more tokens and that changes cost and truncation. Translated text can differ from native Korean, so do not base a claim about Korean on translated sets alone. Avoid raw machine-translated tests: [KBS (IJCNLP-AACL 2026)](https://aclanthology.org/2026.aacl-long.198.pdf) found they understate Korean performance.

## Out-of-domain testing

The time budget covers three unseen families: CLIcK, KoNUBench and Belebele. The other tests are optional.

- **Unseen source:** hold out one KLUE-NLI genre at a time. The training file labels six genres, from 3,780 to 4,899 items each.
- **Unseen task family:** train on none of CLIcK, HAE-RAE, KoNUBench, Belebele and HellaSwag.
- **Unseen wording:** rewrite each question and its options without changing the answer.
- **Option changes:** shuffle the order, rename the labels, and vary the number of options from 2 to 10. Report how often the answer flips.
- **Korean surface noise:** vary spacing, honorific level and common typos. A native speaker confirms that a sample of the labels is unchanged.

## Calibration and selective prediction

Calibration has to be tested under domain shift, because that is where Jev-style models are known to fail. In [system-one’s own experiments](https://github.com/mpuig/system-one/blob/main/docs/EXPERIMENTS.md), errors among answers given with at least 0.9 confidence rose from about 2% in-domain to 14–19% on new task families.

- **Lead with log loss and Brier score.** Both reward correct probabilities directly.
- **Report calibration error with equal-mass bins and a debiased estimator.** [Roelofs et al. (2022)](https://proceedings.mlr.press/v151/roelofs22a.html) found equal-mass bins less biased than equal-width bins.
- **Compare four versions of every arm:** raw, one temperature, one temperature per question type, and a temperature refitted with 100 target-domain labels.
- **For ordered scores,** add the ranked probability score, which penalises distant mistakes more than near ones.
- **For selective prediction,** report [AUGRC](https://papers.neurips.cc/paper_files/paper/2024/hash/047c84ec50bd8ea29349b996fc64af4b-Abstract-Conference.html) and the error rate at fixed 50%, 70% and 90% coverage. Never compare two models at the same confidence threshold, because they will answer different shares of items.
- **Test threshold transfer:** set the threshold in-domain, apply it unchanged elsewhere, and report both coverage and error.

* **Compare calibration at matched accuracy.** [An EMNLP 2026 study](https://aclanthology.org/2026.emnlp-main.1144/) shows calibration rankings can reverse once accuracy is controlled.
* **Add two cheap baselines:** label smoothing, and a temperature fitted on English data and applied to Korean.

Low calibration error alone proves little. In the same system-one experiments, a model with 0 of 30 correct on a 77-option task still scored a calibration error of 0.0157, because its probabilities were nearly uniform.

## Statistical testing

There is one primary comparison: candidate against control on Qwen3.5-0.8B, with five seeds. The augmentation comparison is tested only if the primary one passes, so the pair needs no further correction. The 2B result is a replication, reported with its interval.

- **Interval.** Use a paired bootstrap with 10,000 draws that resamples seeds and items together. Resample whole groups where items share a premise or passage: 3 items per premise in KLUE-NLI, and 900 questions over 488 passages in Belebele.
- **Secondary comparisons.** Apply Holm correction across all of them, and label anything else exploratory.
- **Seeds.** Show every seed as a point. Five seeds are not five independent test sets, so never multiply the item count by the seed count.
- **“No difference” claims.** Use an equivalence test with a margin fixed in advance. A non-significant result does not show equality.
- **Effect size.** Give the difference and its interval in the abstract, not only a p-value.
- **Power.** Repeat the detectable-gain calculation with pilot numbers before sealing. [Card et al. (2020)](https://aclanthology.org/2020.emnlp-main.745) found underpowered experiments common in NLP.
- **Sources of variation.** Vary data order, initialisation and training subset together. [Bouthillier et al. (2021)](https://mlsys.org/2021/papers/fc888c06-2fc8-5821-a02c-7ecb2dc6732d) found that data sampling, initialisation and hyperparameter choice all move benchmark results noticeably.

## Computational efficiency

Measure the whole path from text to probabilities, since the backbone usually dominates and a head-only timing flatters the method.

- **Conditions:** laptop plugged in, one fixed power mode, no other GPU work, temperature and clock speed logged to catch throttling.
- **Timing:** 50 warm-up requests, then 1,000 timed ones, synchronising the GPU before each reading. Report median and 95th percentile.
- **Grid:** 64, 128 and 256 tokens; batch sizes 1 and 16; 2, 4 and 10 options.
- **Memory:** peak allocated and reserved by PyTorch, plus the total shown by `nvidia-smi`.
- **Energy:** joules per 1,000 decisions, from GPU power readings.
- **Training cost:** GPU hours per run and for the whole study, including failed and tuning runs.
- **Fairness:** same precision and software for every arm. Never compare your RTX 5050 timings with Xevn’s published Apple M4 Max figures.

## Reproducibility

- [ ] Pin model and dataset revisions, and publish file hashes.
- [ ] Publish split IDs, removed duplicates and per-item predictions for every arm and seed, where licences allow.
- [ ] Record library versions, driver, GPU, precision and the exact command for each run.
- [ ] Provide one command that rebuilds every table from saved predictions.
- [ ] Keep a log of each time a test set was opened, and why.
- [ ] Report stopped pilots and failed runs.
- [ ] List licences. KoBEST, KLUE and Belebele are CC BY-SA 4.0; your notes list KoNUBench as CC BY-NC-SA 4.0 with gated access.
- [ ] Have someone else rerun the primary comparison on a different machine.

## Common reasons for rejection

The first three are the most likely to sink this project.

| Weakness | What a reviewer will say | Prevention |
| --- | --- | --- |
| Known parts under a new name | “This is attention pooling with a gate.” | State the closest prior mechanism and test directly against it |
| Gain smaller than the test can detect | “One point on 397 items is noise.” | Use the four-set average and publish the power calculation |
| Test set reused during development | “The test set guided the design.” | Keep SentiNeg and the read KLUE-NLI premises out of the main claim |
| Baselines tuned less than the proposal | “The adapter baseline collapsed.” | Give every arm the same number of trials, and show them |
| Different backbones or data across arms | “The gain comes from Qwen, not the method.” | Make the claim only within a backbone |
| Contaminated Jev-style comparisons | “These models trained on your tests.” | Compare on unseen families and disclose unknown training data |
| Korean claim with translated or unchecked data | “No native speaker verified this.” | Three native annotators, with agreement reported |
| Calibration shown by one number in one domain | “Expected calibration error depends on binning.” | Log loss, Brier, debiased error and shift tests |
| Claiming to reproduce Jev | “Jev’s architecture is not public.” | Say “Jev-style interface” and claim nothing about its internals |
| Speed claims from the head alone | “The backbone still has to run.” | Report end-to-end latency |

Leakage deserves its own paragraph in the paper. [Kapoor and Narayanan (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856) traced it through 17 fields and 294 affected papers.

## Ranking of the ideas

Each idea gets 1 to 5 on the five criteria below. Originality is also a gate: an idea whose mechanism already exists in close prior work is rejected, whatever its other scores. The weights are a proposal that puts architecture first.

| Criterion | Weight | A score of 5 means |
| --- | --- | --- |
| Architectural originality | 30% | No close work has the same operation, and the difference can be written as an equation |
| Scientific significance | 25% | A positive or a negative result would change what others build |
| Experimental feasibility | 20% | Fits 8 GB, with an expected gain the test sets can detect |
| Suitability for a Q1 journal | 15% | One clear claim that survives the rejection table above |
| Contribution to Korean AI | 10% | Depends on a property of Korean, and leaves reusable data or code |

### The eight directions from the literature review

Segmentation-consistent delta memory ranks first, provided its stop test passes. The ideas come from the [literature review](1-literature-review.md). The scores here are a second, stricter judgement, made after searching again for close prior work.

| Rank | Direction | Originality | Significance | Feasibility | Q1 fit | Korean AI | Weighted score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Segmentation-consistent delta memory | 4 | 4 | 3 | 4 | 5 | 3.90 |
| 2 | Coherence projection across questions | 3 | 5 | 4 | 4 | 2 | 3.75 |
| 3 | Involutive polarity operator (double negation) | 3 | 3 | 4 | 3 | 5 | 3.40 |
| 4= | Unit-equivariant ordinal readout | 3 | 3 | 4 | 3 | 4 | 3.30 |
| 4= | Case-keyed argument order | 4 | 3 | 2 | 3 | 5 | 3.30 |
| 6 | Depth-martingale exits | 3 | 4 | 4 | 3 | 1 | 3.25 |
| 7 | Simultaneous option write in recurrent layers | 3 | 3 | 2 | 3 | 1 | 2.60 |
| 8 | Function-morpheme routing | 2 | 2 | 3 | 2 | 4 | 2.40 |

First place holds if all five criteria count equally; second and third then tie. Function-morpheme routing fails the originality gate, because routing by word already exists.

### Why some scores are lower than in the review

The extra search found related work that the review does not list. Preprints appear here only as novelty checks, not as evidence.

| Direction | Closest work found | What is still new |
| --- | --- | --- |
| Segmentation-consistent memory | [GRU-D (Scientific Reports, 2018)](https://www.doi.org/10.1038/S41598-018-24271-9) decays by elapsed time instead of per step. A November 2026 preprint, [SDG](https://arxiv.org/html/2611.26637), adds decay at fixed 64-token boundaries | A decay budget shared within a Korean word, and invariance to how that word is split |
| Coherence projection | [Semantic Probabilistic Layers (NeurIPS 2022)](https://proceedings.neurips.cc/paper_files/paper/2022/hash/c182ec594f38926b7fcb827635b9a8f4-Abstract.html) guarantee given constraints. A [forecasting preprint](https://arxiv.org/pdf/2611.17735) uses Euclidean projection as a baseline | Relations learned from the question text, inside one forward pass |
| Polarity operator | A [November 2026 preprint](https://arxiv.org/pdf/2611.23185) already describes polarity as a product of signs, in English and as an analysis | A trainable operator, and Korean double negation |
| Unit-equivariant readout | [Villar et al. (JMLR, 2023)](https://jmlr.org/papers/v24/22-0680.html) impose exact unit equivariance on numeric inputs | Quantities and thresholds written in text |

Two other scores fell for practical reasons. The option-write idea has room for about 0.8 points by the review’s own estimate, below the 1.2 points the primary endpoint can detect. Case-keyed order changes how a pretrained backbone encodes position and needs reliable case labels.

### What the top three need from this plan

| Direction | Primary comparison | Stop test, before any training |
| --- | --- | --- |
| Segmentation-consistent memory | Log loss on Korean text whose words are split differently, with clean-text accuracy inside the 1.5-point guardrail | Re-split words without changing meaning. Stop if probabilities move no more in the hybrid than in an attention-only model |
| Coherence projection | Log loss at matched accuracy, never coherence alone | Apply projection with correct, hand-given relations. Stop if log loss does not fall |
| Polarity operator | Accuracy on unseen double-negation items, natively written and checked | Train an ordinary head on the same pairs. Stop if it does equally well |

The first stop test needs one extra control, because a hybrid and an attention-only model differ in more than their memory. Inside the hybrid, rescale the decay so that each word gets the same total whatever its split, and check that sensitivity drops. Choose the threshold in advance, and use selection data rather than test data.

For its two backbones, use [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) and Qwen3.5-2B. The 0.8B model has 24 layers, 18 of them Gated DeltaNet. Both come from one family, so state that limit in the paper. Training either on 8 GB is still unmeasured.

**Recommendation.** Run the first stop test now. If it fails, choose between coherence projection, which scores higher, and the polarity operator, which keeps the Korean focus and reuses your negation code.

### The five designs from the code analysis

None of the five overtakes segmentation-consistent memory at 3.90. The designs come from the [source-code analysis](2-code-analysis.md). Their originality scores rely on that report’s own search, which has not been repeated here.

| Design | Originality | Significance | Feasibility | Q1 fit | Korean AI | Weighted score |
| --- | --- | --- | --- | --- | --- | --- |
| Case-gated phrase writes | 4 | 3 | 3 | 3 | 5 | 3.50 |
| Verb endings as state operators | 3 | 4 | 3 | 3 | 5 | 3.45 |
| Commutative option merge | 3 | 3 | 3 | 3 | 1 | 2.80 |
| One evidence score for all question types | 2 | 3 | 5 | 2 | 1 | 2.75 |
| Interference-based confidence | 3 | 3 | 3 | 2 | 1 | 2.65 |

The code analysis puts the commutative option merge first. It scores lower here for two reasons: it has no Korean motivation, and it is essentially the option-write idea above, whose expected gain is too small to detect. In the code analysis’s own small synthetic test, a simpler block placed after the backbone did as well as the merge. The single evidence score fails the originality gate.

The two Korean designs would sit third and fourth overall. Both need test items checked by native speakers, which the segmentation idea avoids.

## Sources

Test-set sizes for YNAT, KLUE-NLI and KLUE-STS were counted from the files in the KLUE repository. Detectable gains were calculated for this plan with a paired normal approximation, and checked by simulation for most rows.

- **Test data:** [KLUE](https://github.com/KLUE-benchmark/KLUE) · [KoBEST, COLING 2022](https://aclanthology.org/2022.coling-1.325/) · [CLIcK, LREC-COLING 2024](https://aclanthology.org/2024.lrec-main.296) · [HAE-RAE Bench, LREC-COLING 2024](https://aclanthology.org/2024.lrec-main.704.pdf) · [Thunder-KoNUBench, Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.324.pdf) · [Belebele](https://huggingface.co/datasets/facebook/belebele/blob/main/README.md) · [KorNLI, Findings of EMNLP 2020](https://aclanthology.org/2020.findings-emnlp.39)
- **Statistics:** [Dror et al. (2018), choosing significance tests for NLP](https://aclanthology.org/P18-1128/)
- **Your repository:** [research assessment](https://github.com/jessieangelicauni/AXPilotInternal/blob/main/docs/Q1_RESEARCH_ASSESSMENT.md) · [dataset notes](https://github.com/jessieangelicauni/AXPilotInternal/blob/main/docs/DATASETS.md) · [calibration pilot code](https://github.com/jessieangelicauni/AXPilotInternal/blob/main/research/kornli_confidence/validate.py)

The KoBEST and KorNLI item counts were read from the authors’ preprints of those two papers.

Model cards and company pages are cited for facts about those systems only. They are not peer-reviewed evidence.
