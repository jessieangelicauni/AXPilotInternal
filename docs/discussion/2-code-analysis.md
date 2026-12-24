# Source-level analysis of Jev-inspired and Korean models

Dec 24, 2026

## Summary

None of the inspected Korean decision models adds a mechanism for Korean inside the network. The Korean adaptation is in training data, vocabulary or fine-tuning, so the architecture is where an original contribution is possible.

- **Published code is thinner than the repository names suggest.** The Xevn and Kanana repositories hold no model code. Their architecture had to be read from Hugging Face files.
- **Order and comparison pull against each other.** Models that read options in sequence can compare them, but order affects the result. Models that keep options apart avoid that, but cannot compare.
- **The recurrent layers are the opening.** Qwen3.5 uses them in three of every four layers. The designs here change how those layers write to memory.
- **Recommendation:** keep segmentation-consistent memory as the main study. Hold Design 2, Korean phrase writes gated by case particles, as the backup.
- **Evidence so far is limited.** Design 1 works in a small synthetic test, but an existing simpler method did equally well. No design has been tested on Korean text or a pretrained model.

## What was inspected

Two of the five listed repositories contain no model code. Xevn’s GitHub repository holds a README, charts and a web page; Kakao’s holds a README and images. For both, the evidence below comes from the files published on Hugging Face instead.

| Project | Commit | What the repository contains | Evidence used here |
| --- | --- | --- | --- |
| [Xevn](https://github.com/Nhahan/Xevn) | 6bddb66 | README, charts, web page | `config.json`, `temps.json`, `xevn_infer.py` on [Hugging Face](https://huggingface.co/quevirus/Xevn-4B) |
| [system-one](https://github.com/mpuig/system-one) | ed076ed | Full code, adapters, experiment log | Source, adapter files, training manifests |
| [kanana](https://github.com/kakao/kanana) | f064aae | README and images | Configs on Hugging Face |
| [KoELECTRA](https://github.com/monologg/KoELECTRA) | 024fbdd | Pretraining and fine-tuning code | Source and configs |
| [KLUE](https://github.com/KLUE-benchmark/KLUE) | 3efd987 | Data only | Data, plus code in [KLUE-baseline](https://github.com/KLUE-benchmark/KLUE-baseline) |
| [Kev](https://github.com/jaredpalmer/kev) (added) | c81e69a | Full code, evaluation suites, research log | Source and model card |
| [jev-open-source](https://github.com/dheeraj00001/jev-open-source) (added) | 8eac50e | Full training code | Source |
| [hdatf-Decision-4B-ko](https://github.com/hdatf-admin/hdatf-Decision-4B-ko-v1) (added) | 5d3d384 | Predictions of 16 models on 82,452 Korean items | Prediction files, model card |
| [Kanana decide 3B](https://huggingface.co/kakaocorp/kanana-2-v-decide-3b-2611) (added) | Hugging Face | Kakao’s own decision model | Config and modeling file |

Hugging Face files were read through a page-fetching tool that summarises, because this environment cannot download from Hugging Face. No model weights were run. Items marked † in the tables rest on a model card alone.

## Technical comparison

The decision models share one recipe: a pretrained backbone, one forward pass, and a softmax over options. They differ mainly in how options reach the softmax.

### Backbone

| Model | Type and attention | Layers | Hidden | Heads (KV) | Parameters |
| --- | --- | --- | --- | --- | --- |
| Xevn-4B | Causal hybrid: 24 Gated DeltaNet and 8 full-attention layers | 32 | 2,560 | 16 (4) | 4,206M text |
| Kev-4B | Same Qwen3.5-4B hybrid | 32 | 2,560 | 16 (4) | 4,206M frozen, 33.8M trained |
| hdatf-4B-ko | Same hybrid | 32 | 2,560 | 16 (4) | 4,539M with vision |
| system-one 0.6B | Causal Qwen3, full attention | 28 | 1,024 | 16 (8) | 596M frozen, 4.6M LoRA |
| system-one 2B | Causal MiniCPM5-2B | 42 | not read | not read | 8.6M LoRA |
| jev-open-source | Causal Qwen2.5-1.5B, full attention | not read | 1,536 | not read | LoRA rank 32 plus heads |
| Kanana decide 3B | Causal decoder, full attention, YaRN positions | 32 | 2,560 | 32 (8) | 3,181M text |
| Kanana 1.5 2.1B | Causal decoder, full attention | 32 | 1,792 | 24 (8) | 2,087M |
| Kanana 1.5 15.7B-A3B | Mixture of experts: 64 experts, 8 active | 32 | 2,048 | 32 (8) | 15,434M |
| KoELECTRA base v3 | Bidirectional encoder | 12 | 768 | 12 | 112M |
| KoELECTRA small v3 | Bidirectional encoder, 128-d embeddings | 12 | 256 | 4 | 14M |
| KLUE-RoBERTa small / base / large | Bidirectional encoder | 6 / 12 / 24 | 768 / 768 / 1,024 | 12 / 12 / 16 | 68M / 111M / 337M |

Parameter counts come from instantiating each configuration in PyTorch, or from the released adapter files. The Qwen3-0.6B, KoELECTRA small, KLUE small and KLUE large counts use published or default configuration values.

### Decision path

| Model | Decision head | Probability output | Training loss | Calibration |
| --- | --- | --- | --- | --- |
| Xevn-4B | Rows of the tied vocabulary matrix for option letters | Softmax over at most 26 letters | Not published | Fixed temperatures 1.1 / 1.2 / 1.2; yes/no values between 0.2 and 0.8 snapped to 0.2 or 0.8 |
| Kev-4B | Pointer: two 256-d projections, option end token against decide token | Softmax over up to 255 options | Cross-entropy; optional Brier, focal and ordinal terms in code | One temperature, 2.41 |
| hdatf-4B-ko† | Frozen readout from its base model | Softmax over options | Cross-entropy on option logits | One temperature, 2.5324 |
| system-one | Letter rows; optional per-candidate yes/no pass | Softmax over 26 letters, or yes-probabilities divided by their sum | Cross-entropy, plus ranked probability score on ordinal rows | Temperature per question type, optionally per workload |
| jev-open-source | Linear yes/no head, linear 10-level head, pointer for choice | Three separate softmaxes | Smoothed cross-entropy, Gaussian soft labels, 1-Wasserstein, entropy penalty | Temperature per question type |
| Kanana decide 3B | None: request and candidates embedded separately | Softmax over scaled cosine similarity | Not published | Stored temperature 0.056 |
| Nari 4B† | Two self-attention layers across options, averaged with letter readout | Softmax | Log loss, Brier, ranked probability, KL to base | Temperature by type and option count |
| KoELECTRA | Standard classification, tagging or span head | Softmax over fixed labels | Pretraining: generator loss × 1 plus replaced-token loss × 50 | None |
| KLUE baselines | Task heads; biaffine for parsing, gated copy decoder for dialogue state | Softmax over fixed labels | Cross-entropy per task | None |

### Inference, cost and trade-offs

L is state length, Q the number of questions, K the options per question and B the option length.

| Model | Inference procedure | Dominant cost per request | Strength | Weakness |
| --- | --- | --- | --- | --- |
| Xevn-4B | One full pass per question, no cache | Q full passes over L + KB | Simple; strong Korean multiple choice | State recomputed per question; 26-option cap |
| Kev-4B | State once, then one row per question from its cache | One pass over L, then Q passes over KB | Exact isolation between questions; best documented | Option order can change the answer |
| system-one | Independent by default, shared prefix optional | Q passes, or Q × K in candidate mode | Rigorous provenance and negative results | Runs only on Apple MLX |
| jev-open-source | One pass per question | Q full passes | Trains on small GPUs in PyTorch | Entropy penalty is not a proper scoring rule |
| Kanana decide 3B | Request and candidates in separate passes; candidates cached | Q passes over L, plus uncached candidates | Order-invariant; reusable candidates | Options never see each other |
| KoELECTRA, KLUE | One encoder pass per task | Quadratic in at most 512 tokens | Very cheap; Korean-specific vocabulary | Fixed labels need retraining |

In the hybrids, the 24 DeltaNet layers cost linear time in sequence length and the 8 full-attention layers cost quadratic time.

## Findings the project descriptions do not state

**Xevn changes its yes/no probabilities by rule.** The released helper replaces any yes/no value between 0.2 and 0.8 with 0.2 or 0.8. In the [published predictions](https://github.com/hdatf-admin/hdatf-Decision-4B-ko-v1/tree/main/eval/predictions), 47.1% of Xevn’s two-option answers sit exactly on one of those values, and 73% on the KoBEST word-sense task. A threshold inside that range cannot rank those cases, so calibration figures should be reported before and after this step. The zero-shot Qwen3.5-4B row in the same files shows 44.8%, which suggests it was scored through the same step; the files do not say.

**Kev cannot isolate options on its current backbones.** `kev/model.py` implements option isolation with an attention mask, then raises an error for hybrid backbones because recurrent layers ignore masks. Every current Kev is a hybrid. Its model card confirms that option order can change an answer.

**system-one’s candidate mode is not probabilistically coherent.** `combine_views` divides each yes-probability by the sum. For three options at 0.9, 0.5 and 0.1 this gives 0.60, 0.33 and 0.07. Conditioning independent yes/no events on exactly one being true gives 0.89, 0.10 and 0.01.

**system-one’s wide-option support is untested in quality.** Its own log reports 0 of 30 correct on a 77-option task in candidate mode. That was a pilot on a 135M model.

**Kakao’s decision model has no decision head.** It embeds the request and each candidate separately and compares them by cosine similarity. This makes it order-invariant, but one option cannot affect how another is read.

**KoELECTRA selects on test data for some tasks.** When a task has no development file, `run_seq_cls.py` evaluates every checkpoint on the test set. The sentiment task (NSMC) is configured this way. Its published score is not a clean baseline; retrain with a development split.

**KoELECTRA’s repository describes v1, not v3.** Both pretraining configs and `vocab.txt` have 32,200 entries, while v3 uses 35,000. The v3 pretraining configuration is not in the repository.

**Neither KoELECTRA nor KLUE-baseline measures calibration.** No calibration error, Brier score or temperature code exists in either.

## Similarities and differences

The Korean decision models inspected are adaptations of existing backbones, not new Korean architectures. Xevn, hdatf, Nari and ThakiCloud’s K-Decision 4B all start from Qwen3.5-4B. Kakao’s model uses its own backbone. NomaDamas’ KoJev-v0 uses SK Telecom’s A.X encoder and scored near chance on KoBEST by its own card.

No inspected decision path contains a component for Korean particles, verb endings or free word order. Korean adaptation comes from data and vocabulary.

The important architectural difference is whether options can influence one another and whether their order matters:

| System | Options interact | Order-invariant | Where |
| --- | --- | --- | --- |
| Kev, Xevn, system-one letters | Yes | No | Throughout the backbone |
| Nari 4B† | Yes | No | Backbone, then a head across options |
| Kanana decide 3B | No | Yes | Separate encoders |
| [Rev](https://arxiv.org/abs/2612.17970) | No | Yes | Isolated paths, including DeltaNet layers |
| [Jeva](https://arxiv.org/abs/2610.18773) | Yes | Yes, by design | One block after the backbone |
| [Set-LLM](https://neurips.cc/virtual/2025/poster/119079) | Yes | Yes | Attention layers only |

None of these does both inside the recurrent layers of a hybrid backbone. That is the opening Design 1 addresses.

## Answers to the six questions

### 1. Components already well researched

A paper built mainly on any of these would be rejected as incremental:

- Letter-token and pointer readouts, LoRA on a frozen backbone, and temperature scaling.
- Shared-state caching and question isolation. [Flide](https://arxiv.org/abs/2610.42148) already forks DeltaNet states exactly.
- Order invariance through isolated options, including on hybrids ([Rev](https://arxiv.org/abs/2612.17970)).
- A set-attention block over options after the backbone ([Jeva](https://arxiv.org/abs/2610.18773)).
- Discounting duplicate options ([clone-invariant heads](https://arxiv.org/abs/2611.39947)).
- Replaced-token pretraining and Korean WordPiece vocabularies.

### 2. Components with genuine limitations

- **Option handling in recurrent layers.** Current systems give up either interaction or order invariance inside the backbone.
- **Coherence across question types.** [One study](https://arxiv.org/abs/2609.33209) finds Jev’s yes/no and choice probabilities for the same label differ by 0.09 on average, and proposes no architectural fix.
- **Calibration.** One temperature cannot reorder confidences. system-one’s own log shows in-family calibration failing under distribution shift.
- **Korean structure.** Word order and predicate endings have no dedicated mechanism in any inspected decision model.

### 3. What can be improved without combining existing models

The recurrent update itself. A DeltaNet layer stores context in a matrix that each token rewrites in sequence. Changing how independent segments are written into that matrix is a change to the layer, not an added module.

### 4. New mechanism that could be developed

A commutative segment write: start every unordered segment from the same state, compute each segment’s change, and add the changes. Order then has no effect by construction. It applies to answer options in any language and to freely ordered phrases in Korean.

### 5. What is realistic in PyTorch

All five designs below. The merge needs no custom GPU kernel, because the Transformers implementation of the DeltaNet update accepts a starting state and returns the final one. A 110-line prototype reproduced the library’s layers to within 6 × 10⁻⁷.

Training a new Korean backbone from scratch is not realistic on this laptop. Neither is a custom fused kernel in the first paper.

### 6. What can be trained on about 8 GB

| Option | Weights | Fit on 8 GB |
| --- | --- | --- |
| KoELECTRA or KLUE-RoBERTa base, full fine-tuning | 0.4 GiB in 32-bit | Comfortable: about 1.2 GiB before activations |
| Qwen3.5-0.8B with LoRA (**recommended**) | 1.4 GiB in 16-bit | Yes. Kev documents this size on a 4 GB GPU at batch 1 with accumulation 8 |
| Qwen3-0.6B with LoRA | 1.1 GiB in 16-bit | Yes at small batches. No DeltaNet layers, so it serves only as a control |
| Qwen3-0.6B, full fine-tuning | 6.7 GiB with gradients and AdamW | No practical room for activations |
| Kanana 1.5 2.1B, 4-bit LoRA | About 1.0 GiB | Likely; not tested |
| Qwen3.5-4B, 4-bit LoRA | About 2.0 GiB | Possible at short lengths; not tested, and 4-bit effects on DeltaNet layers are unknown |
| Kanana 15.7B-A3B | About 7.2 GiB in 4-bit | No |

These are calculations from parameter counts, not measurements on an RTX 5050. Batch size matters more than model size: system-one’s 0.6B runs peaked between 12.8 and 39.9 GB on a Mac at batch 8.

## Five new architecture designs

These designs are the backup to the segmentation-consistent memory study. If that study fails its first test, take Design 2 on top of the merge from Design 1. Together they make one claim: a recurrent language model can write unordered content without imposing an order.

| Rank | Design | Originality | Fits 8 GB | Main risk |
| --- | --- | --- | --- | --- |
| 1 | Commutative option merge | High | Yes | Jeva’s simpler late block may do as well |
| 2 | Case-gated phrase writes for Korean | High | Yes | Word order also carries emphasis |
| 3 | Verb endings as state operators | Medium to high | Yes | Overlaps your current negation work |
| 4 | Interference-based confidence | Medium | Yes | May add nothing over maximum probability |
| 5 | One evidence score for all question types | Medium to low | Yes | Close to known probability identities |

This order is a judgement of architectural originality. The experiment plan also weighs significance, feasibility and Korean value, and scores Design 2 highest of the five. No system matching Designs 1 to 3 turned up in searches on 24 December 2026, but this field publishes weekly, so search again before writing.

### Training time on the RTX 5050

Designs 1 and 2 together are planned at 30 hours of training, inside a two-day limit for the whole study. The plan is 15 runs on Qwen3.5-0.8B with LoRA, each capped at 2 hours.

| Design | Runs (three seeds each) | Training cap |
| --- | --- | --- |
| 1 | 9: no mechanism, Jeva-style late block, option merge | 18 hours |
| 2, added to Design 1 | 6: gated phrase writes, same writes with shuffled particle labels | 12 hours |
| 3 | 9: no operator, ordinary extra parameters, ending operator | 18 hours |
| 4 | 0: reads the states of the trained Design 1 models | None |
| 5 | 6: separate heads, one evidence score | 12 hours |

A 2-hour run holds about 8,000 examples of 256 tokens if the laptop trains at 285 tokens per second. By a rough count of 4.5 billion operations per token, that needs about 1.3 trillion operations per second sustained. This is a calculation, not a measurement.

Time 100 training steps of each variant before starting. The merge needs extra passes, so it will be the slowest. If it exceeds 2 hours, cut the examples equally for every variant. Three seeds and one backbone can only detect fairly large effects, and evaluation time is extra.

### Design 1: Commutative option merge

Every option starts from the state left by the document and question. Each option’s change to that state is computed separately, then all changes are added.

*Diagram: Adding state changes makes option order irrelevant (Design 1: commutative option merge in one recurrent layer)*

Document and question, read once\
Read option A alone\
Read option B alone\
Read option C alone\
Add the changes to the shared state\
change from A\
change from B\
change from C\
Decision tokens read all options at once

```latex
S_{\text{merged}} = S_0 + \frac{1}{\sqrt{K}} \sum_{i=1}^{K} \left( S_i - S_0 \right)
```

S₀ is the shared state, Sᵢ the state after reading option i alone, and K the number of options. In attention layers, options share position numbers and cannot see one another. The decision tokens then read the merged state.

- **Detail that breaks invariance if missed:** the width-4 convolution must restart from the question’s last tokens. Otherwise the last option leaks into the decision.
- **Closest work:** Rev isolates options and never merges states. Jeva lets options interact only after the backbone. Set-LLM covers attention only.
- **Contribution to prove:** merging inside every recurrent layer beats one late block at equal parameters.
- **Stop if:** it does not beat a Jeva-style block when the answer depends on comparing options.

A small synthetic test shows that the merge works, but not that it beats the late block. Each variant was a three-layer model trained from scratch for 700 steps, with three seeds. The task was to pick the option with the largest or second-largest value out of four.

| Variant | Accuracy, largest | Accuracy, second-largest | Largest probability change when options are reordered |
| --- | --- | --- | --- |
| Options read in sequence | 100% | 100% | 0.11 to 0.13 |
| Options kept apart | 100% | 49% to 50% | Under 0.000001 |
| Jeva-style late block | 100% | 100% | Under 0.00001 |
| Commutative merge | 100% | 100% | Under 0.00001 |

No variant changed its final answer when options were reordered after training. The merge took about 1.7 times as long to train as reading in sequence, on a CPU. A harder task is needed to separate it from the late block.

### Design 2: Case-gated phrase writes for Korean

Korean case particles mark who did what, so marked phrases can often move before the verb. Phrases in a clause are written separately and added as in Design 1. A gate, predicted from the particle, mixes this with the ordinary sequential write.

```latex
S_{\text{clause}} = (1-g)\, S_{\text{seq}} + g \Big( S_0 + \sum_{p} (S_p - S_0) \Big), \qquad g = \sigma(w^{\top} h_{\text{particle}})
```

- **Why a gate:** unmarked phrases depend on order, and reordering can shift emphasis. Full invariance would be linguistically wrong.
- **Closest work:** Set-LLM treats sets supplied by the user. No clause-level version for case-marking languages was found.
- **Test:** meaning-preserving reorderings checked by native speakers, against sequential training with the same reordered data.
- **Stop if:** data augmentation alone gives the same robustness.

### Design 3: Verb endings as state operators

In Korean, negation, conditionals and modality often arrive at the end of the clause, after its content is stored. An ending token applies a small learned transformation to everything written since the clause began.

```latex
S \leftarrow S_c + (S - S_c)\left( I + U\, \mathrm{diag}(d(h_{\text{ending}}))\, V^{\top} \right)
```

S\_c is the state at the start of the clause; U and V are low-rank matrices.

- **Closest work:** gated DeltaNet can erase or add by key, but cannot transform a whole clause in one step. Matrix-based composition is an older idea in recursive networks and must be cited.
- **Relation to your repository:** your classifier predicts negation scope from finished features and uses annotated spans. This acts inside the backbone, needs no scope labels and covers more than negation. Your classifier should be a baseline.
- **Stop if:** it does not beat that classifier and an equal-size LoRA on unseen ending constructions.

### Design 4: Interference-based confidence

Design 1 produces a separate state change for each option. When those changes overlap strongly, the options compete for the same memory. That overlap sets a temperature for each question.

```latex
I = \frac{\sum_{i \ne j} \left| \langle \Delta_i, \Delta_j \rangle \right|}{\sum_i \lVert \Delta_i \rVert^2}, \qquad T(x) = \mathrm{softplus}(a + b\,I)
```

- **Why it matters:** a single temperature cannot reorder confidences across questions. A per-question temperature can.
- **Closest work:** uncertainty read from [hidden-state trajectories](https://arxiv.org/abs/2605.22864).
- **Relation to your repository:** your calibration-transfer study was stopped because recalibration already fixed coverage. This targets the ranking of cases, which recalibration cannot fix.
- **Stop if:** it does not beat maximum probability and entropy at equal coverage. It depends on Design 1.

### Design 5: One evidence score for all question types

Each option gets one evidence score u. The yes/no probability is its sigmoid. Choice conditions on exactly one option being true, which is a softmax over the same scores. Rating levels use ordered thresholds on one score.

```latex
q_i = \sigma(u_i), \qquad P(i \mid \text{exactly one}) = \frac{e^{u_i}}{\sum_j e^{u_j}}, \qquad M = \sum_i q_i \prod_{j \ne i} (1 - q_j)
```

M is the probability that exactly one option holds, so a low M signals “none” or “several” without a separate head.

- **Closest work:** Jeva’s separate coverage estimate, semantic loss and one-versus-all classifiers.
- **Limit:** the choice output is still a softmax. The gain is agreement between question types, and the identity assumes independent options.
- **Best use:** an ablation in the main paper, not a paper of its own.

### Ideas rejected

- KoELECTRA with a pointer head, or Qwen with Korean data: existing parts, no new mechanism.
- A set transformer over options: Jeva already does this.
- Pure option isolation on hybrids: Rev already does this.
- A Korean mixture-of-experts router: no defensible mechanism, and it does not fit the hardware.
- Dropping weak options at middle layers: a [2026 preprint on adaptive computation](https://arxiv.org/abs/2611.16321) appears close, and its full text could not be opened.

## Limits and unverified points

- **No pretrained model was run.** Hugging Face downloads were blocked here. Statements about model behaviour come from code, configurations and published prediction files.
- **Hugging Face files were read through a tool that summarises pages.** Check any configuration value against the original file before citing it in a paper. GitHub code was read directly.
- **Some training details are not public.** No training code was found for Xevn or Kakao’s decision model. Items marked † come only from a model card.
- **No GPU was available.** Memory fit and training time are calculations.
- **The novelty check is incomplete.** Several long papers were read only in part. Two could not be opened: arXiv 2611.16321 on adaptive computation, and 2612.23866 on jina-decision. Repeat the search before submission.
- **The closest rivals are mostly arXiv preprints.** They are used here only to test novelty. They are not proposed as sources for your literature review.
- **The Korean assumptions need checking.** A native speaker or linguist should confirm when reordering case-marked phrases keeps the meaning.
