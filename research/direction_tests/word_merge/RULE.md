# Can Jev read Korean with one vector per word after a few layers? (written before the run)
Source limitation: K-Token Merging, EMNLP 2026 main.19, merges fixed blocks of K tokens regardless of corpus statistics; adaptive compression is left to future work.
No training. Qwen3.5-0.8B, public MMMLU Korean questions already seen in earlier runs (test and reserve splits stay closed).
After layer L (4 or 8) the question and options are shortened by averaging neighbouring hidden states:
NONE no merge; WORD one vector per whitespace-separated Korean word; EVEN equal-size blocks with exactly the same number of vectors as WORD.
Pass, at the same L: WORD loses at most 2 accuracy points against NONE, AND WORD has lower log loss (one temperature per condition) than EVEN with the 95% interval above 0.
If WORD is not better than EVEN, word boundaries add nothing over the published method and the idea is dropped.

# Result: FAILED, dropped (n = 186, 51% of vectors kept)
WORD accuracy against NONE: -0.075 at L4, -0.070 at L8 (limit -0.02). WORD log-loss gain over EVEN: +0.008 (-.011 to .026) at L4, +0.018 (-.010 to .045) at L8.
Not tested: the same merge after training.
