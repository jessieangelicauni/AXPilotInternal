# Rule for the second and last layer form (written before the run, 2026-12-24)

Data: the same 412 SCRIPTS Korean dialogues, frozen Qwen3.5-2B, 5 folds x 4 seeds, same fold seeds 0-3.

Layer: each sentence ending i gives a learned score g(h_i). Speaker A adds it, speaker B subtracts it: d = sum(s_i g(h_i)) / sqrt(n).
A learned symmetric threshold t = softplus(mean m(h_i)). Logits: [d - t, 0, -d - t] for A>B, equal, A<B. Swapping A and B flips the answer exactly.

Main setting, fixed now: features after layer 12, sentence-final token, PCA 100 fitted on training folds. Layers 8 and 20 are reported only as extra information.

Pass only if all three hold:
1. Accuracy above 69.0%.
2. Above "ordinary head + polite-ending counts" on the same folds, 95% paired bootstrap interval above 0.
3. Above an ordinary head that gets the same sentence-ending features and swapped examples.

Any miss: the idea is dropped. No third form.
