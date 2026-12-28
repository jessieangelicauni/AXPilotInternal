# Ideas that were tried before this paper

This page lists every research idea that was tested in this project, its main result and why it was stopped, so that
the same idea is not tested twice by mistake. Most tests were small. Their numbers were good enough to stop an idea, but
they are not evidence for a paper. The old code of the first ideas and of numbers 18 to 34 is in the Git history, in commit
`a787dcc` and before. The code of numbers 1 to 17 was kept on a separate branch and ends with commit `b6f8cc5`.

All dates are in December 2026.

## First ideas

| Idea | Main result | Why it stopped |
|---|---|---|
| Linear classifier or small adapter on a frozen Qwen3-0.6B | Same accuracy on SentiNeg; on KLUE-NLI the difference depended on the learning rate | The first difference came from the settings |
| Effect of sharing source sentences between training and test in SentiNeg | -1.3, +1.0 and +0.3 points in three runs | No stable effect |
| Moving a confidence threshold from KLUE-NLI to KorNLI | More questions answered with lower accuracy in one of two models | One pair of datasets cannot explain the cause; close work exists |
| Literal or natural wording of the premise | The two models changed in opposite directions | Written examples, no clear effect |
| Removing or replacing the premise to rank answers | +3.7 points and -1.6 points; both intervals include zero | Needed 5 points in both models |

## 24 December: new layers and Korean language features

| No. | Idea | Main result | Why it stopped |
|---|---|---|---|
| 1 | Memory per word instead of per token | Answers changed 4.3% less; 20% was needed | The supposed cause was small |
| 2 | Consistent answers to linked questions | All three rules missed with the 0.8B model | Not better than asking once |
| 3 | A layer that reverses the answer for double negation | 84% against 42% without such training examples, but 96% for an ordinary head with examples | It harmed the forms it was trained on, and the formula was known |
| 4 | Double negation with 응/아니 (yes/no) | 38% on 356 real answers; a simple rule reached 84% | It worked only on scripted dialogs |
| 5 | Effect of negation by form and speaker | Not trained | The same as number 3 in mathematics |
| 6 | Meaning of 예/아니 in parliament records | A table with four rows reached 84%, a small head 77 to 82% | A finding about data, not a method |
| 7 | Reading only the last token of each word | 87% agreement with the full model; random tokens gave 90% | Not better than chance |
| 8 | Words with different Hanja | The 4B model was right in 23 of 26 cases | The problem shrinks in larger models |
| 9 | Typing errors in Hangul | A spelling list restored the accuracy to 88% | No new layer is needed |
| 10 | Who has the higher rank in a conversation | 68.7% against 69.0% | Lost to an ordinary head |
| 11 | Comments that depend on context | 70.7% against 75.5% | Lost to an ordinary head; the dataset had a flaw |
| 12 | Reading probabilities from all layers | Calibration error 0.163 against 0.161 | The new part added nothing |
| 13 | Correcting probabilities with pairs of English and Korean questions | Good on the first data, too small a gain on 1,000 new questions | Missed its rule |
| 14 | Correcting the memory of Gated DeltaNet after reading | No gain | The correction restored nothing |
| 15 | Reading again with the memory of the first reading | -0.012 (-0.043 to 0.019) | No clear gain |
| 16 | One vector per Korean word after layer 4 or 8 | 7.0 to 7.5 points lost; 2 were allowed | Word borders added nothing |
| 17 | 4-bit weights harm Korean more than English | Answers changed in 54% (Korean) and 60% (English) | Not true |

## 25 to 28 December: training inside the model, and pruning

| No. | Idea | Main result | Why it stopped |
|---|---|---|---|
| 18 | Loss of long-distance memory after LoRA | +0.004 and -0.024; +0.03 was needed | The supposed damage does not exist |
| 19 | Attention memory that adapts itself | Korean lost less than English | Already in a preprint |
| 20 | Reliable decisions on Korean questions | Ordinary fine-tuning already repairs much | Little left to improve |
| 21 | A 4B model teaches a 0.8B model | 64.2% against 64.4% with ordinary labels | No gain |
| 22 | Does Korean fine-tuning help only on its own dataset? | 75% of the gain moved to other datasets | The guess was wrong |
| 23 | Word meaning in two sentences (WiC) | 71.7%; KLUE-RoBERTa reached 85.0% | Far behind a Korean encoder |
| 24 | Joining the memory of the options | 8.2 points worse than reading them alone | No gain |
| 25 | Matching options with the memory of the question | 63.1% against 65.0% | Lost to ordinary training |
| 26 | Options that read the memory of other options | 62.8% against 64.8% | Lost to ordinary training |
| 27 | Recurrent layers that read in both directions | 70.8% against 71.4% | Not better, and slower |
| 28 | A Korean encoder as teacher | The encoder led only on WiC | Stopped before training |
| 29 | Choosing model size and number of layers before training | Passed its own rule, but a one-line rule was as good | The simple rule is enough |
| 30 | "Keep at least half of the layers" for every model | Two Qwen3 models with half of the layers stayed at guessing | Reported in the paper |
| 31 | The pruned model is much faster at equal accuracy | 1 of 3 pairs; 2 were needed | Reported in the paper |
| 32 | Predicting failures from the layer where the answer forms | 5 of 8 right; 7 were needed | Reported in the paper |
| 33 | Training letters and option content together | 0 of 4 models gained; 3 were needed | Reported in the paper |
| 34 | Applying the pruned models to categories they were not trained on | Only a pilot with other models was run | Cancelled: the paper is about the method |

Not tested because they were already published: joining the tokens of a Korean word, removing context tokens by depth,
choosing where to put LoRA in hybrid models, and training the first state of the recurrent layers.

## Lessons

1. Compare with a well-tuned ordinary classification head first.
2. Compare with a simple rule. Several trained models lost to a rule of one line.
3. Test on real public data from the beginning.
4. Check whether more training examples or a larger model already solve the problem.
5. Compare the formula with earlier work, not only its name.
6. Write the rule for success before the test, and stop when it is missed.
7. Repeat a good result on new questions. A prediction must be tested on new cases.
8. Check datasets for flaws, for example answers that can be guessed from one part of the input.
9. Measure time with the fast programs of the library and with texts of different length.
10. Do not say "cannot" after two epochs. With six epochs the letters improved.
11. Use the start token of a model if it has one.
12. Read the closest preprints before claiming that something is new.

## Test questions that were already used

These questions cannot serve as a clean test any more:

- all 397 SentiNeg test questions, 750 of 1,000 KLUE-NLI test premises, 750 KorNLI test premises, and LEAP-NLI
- at least 2,000 Korean MMMLU questions
- 412 SCRIPTS dialogs and 600 KOCOH examples
- the KoBEST test splits and the first 3,000 shuffled KMMLU test questions, which were used by this paper and the study
  before it (number 21)
