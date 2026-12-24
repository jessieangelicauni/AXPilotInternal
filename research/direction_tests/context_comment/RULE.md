# Context-dependent comments (KOCOH, LREC 2026): rule written before the run, 2026-12-24
Frozen Qwen3.5-2B, 200 groups drawn with seed 0: one comment that is hateful in its real context (type 1), the same comment in another context (type 2), another comment in the same context (type 3). 5 folds by post, 4 seeds. Heads: logistic regression on PCA 100 fitted on training folds.
- Layer under test: reads only h(context, comment) - h(comment alone) - h(context alone) + h(neither), last prompt token after layer 16. It is zero when context changes nothing.
- Rivals: ordinary head on h(context, comment); ordinary head on all four states; character TF-IDF of context and comment.
Main score: balanced accuracy. Layers 12 and 20 are extra information only.
Go on only if the new layer beats every rival by at least 3 points, with the 95% interval of the difference (bootstrap over posts) above 0. Otherwise drop it.
