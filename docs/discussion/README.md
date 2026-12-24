# Record of the project discussion, 24 December 2026

This records what was asked, found and decided, so the work can continue without the original chat.
It is a summary, not a transcript; the owner's short messages are quoted as written.

To continue on another laptop, follow [LANJUTKAN.md](../LANJUTKAN.md).

## The three reports

These are copies made on 24 December 2026. The literature review was copied again at 22:30 Jakarta time and includes the
afternoon and evening tests.

1. [Literature review and research gaps](1-literature-review.md): 48 paper records, eight directions, 12 gaps.
2. [Source-level analysis of Jev-inspired and Korean models](2-code-analysis.md): comparison and five designs.
3. [Experiment plan](3-experiment-plan.md): tests, baselines, statistics, time budget and ranking of ideas.

## What was asked for

- An original, Korean-adaptive, Jev-inspired architecture for a Scopus Q1 journal, in PyTorch.
- Architectural novelty before application novelty. No commercial API, and no idea that only combines existing models.
- Literature from 2021 to December 2026 in Scopus-indexed venues, without arXiv, MDPI or predatory journals.
- A gap matrix with at least 10 gaps, and no novelty claim without checking the closest studies.
- Analysis of real source code: Xevn, system-one, Kanana, KoELECTRA, KLUE and related projects, with five new designs.
- A full experiment framework: training and test protocols, Korean-English and out-of-domain tests, baselines, ablations,
  calibration, significance tests, efficiency and reproducibility.
- Hardware: Lenovo LOQ Essential 15 with an RTX 5050, about 8 GB of video memory.

"Propose east genuinely different research directions" was read as eight.

## What was found

- **The repository** was a sound test bed, but its negation head was not a defensible Q1 contribution. Its own notes said
  the main parts were already known, and every manuscript result was pending.
- **Jev** has no indexed paper, and its architecture is unpublished. A paper can compare against its behaviour but cannot
  claim to improve its design. Most reviewed papers were read only as abstracts, and Scopus was not accessible, so check
  each venue's indexing and quartile.
- **Test data:** earlier pilots already read all of the SentiNeg test set and most KLUE-NLI test premises. Neither full
  set can be the final test.

## Decisions, in order

1. **Revise the repository.** The owner: "current implementation doesnt meet requirement of scopus, i want you to revise all
   based on your recommendation. remember the hardware is loq essential 15 with rtx 5050 therefore the research should be
   realistic and didnt take up to 2 days for training." The limit was read as the total for the whole study.
2. **Word memory was tried first**, as the top-ranked direction: a recurrent memory that does not depend on how a Korean
   word is split into tokens. It failed its no-training test. Undoing the extra memory decay removed 4.3% of the change in
   answers, and the rule set beforehand required 20%. See [WORD_MEMORY.md](../WORD_MEMORY.md).
3. **The owner chose "Coherence across linked questions" next**, over Korean double negation and case-marked phrases.
4. **Why two Qwen sizes.** The owner asked: "why need Qwen3.5-0.8B and Qwen3.5-2B?" They are the base models the new layer
   sits on, because training a Korean language model from scratch is not realistic on an RTX 5050. The 0.8B model is the
   main one. The 2B model checks that a result is not a fluke of one size. Xevn-4B and K-Decision use the same family. If
   2B is too slow, the study can run on 0.8B alone with a weaker claim.
5. **Move to another laptop.** The owner asked to stop, push everything and save the discussion in GitHub.
6. **The owner chose Korean double negation**, starting with a test that needs no training.
7. **No human checking or annotation in the study.** Labels come from public datasets.
8. **Double negation was extended to bare 응/아니 answers**, then stopped at 18:59 when the layer lost more than the allowed
   2 points on sentence forms it had been trained on. The formula was also not new.
9. **"korea is korean language, we focus on nlp deep learning and jev."** Topics about Korean society were dropped.
10. **A data-and-finding paper on 예/아니 was declined** in favour of a new architecture.
11. **Problems must come from published limitations:** "seharusnya problem itu diambil dari limitation paper scopus sebelumnnya".
12. **The problem must suit Jev:** "saya mau problemnya yang bisa di tackle oleh jev".
13. **Public data only:** "semua harus pakai dataset dari public bukan buatan sendiri".
14. **Stop early:** "jika ada tanda tanda hasilnya tidak sesuai ekspektasi, maka langsung ganti ide saja".
15. **Probability correction from question pairs** was chosen as a method paper at 21:33 and stopped at 21:41, after it missed its
    rule on 1,000 new questions.
16. **Changing the inside of the model** was chosen at 21:45. Two memory ideas failed by 22:14. Measuring ordinary LoRA training on
    the laptop was chosen next, but it had not run when the search was widened at 22:27.
17. **Now:** save everything here so the same mistakes are not repeated, and look for ideas more widely.

Every direction, its numbers and the lessons: [RIWAYAT_ARAH.md](../RIWAYAT_ARAH.md) (in Indonesian).

## Where the coherence test stands

- **Qwen3.5-0.8B: complete, 1,200 of 1,200 items, and it misses all three rules.** Keeping linked answers consistent did
  not beat asking one question, asking it in other words, or using false relations.
- **Qwen3.5-2B: stopped at 531 of 1,200 items and not scored.** YNAT and KLUE-NLI are complete, BoolQ has 51 of 240.
- The rules require a pass on every model, so this direction already fails as registered. Finishing 2B would show whether
  the 0.8B model was simply too weak. Details: [COHERENCE_TEST.md](../COHERENCE_TEST.md).

## Open questions

- Which direction comes next. Nothing has passed yet.
- Whether ordinary LoRA training already shrinks the gap between Korean and English accuracy.
- The manuscript describes the stopped double-negation layer and must not be submitted.

The RTX 5050 has been measured on reading speed only: at least 86 short texts per second with Qwen3.5-0.8B and 27 with 2B.
