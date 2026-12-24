# Speaker rank with few examples or longer dialogues (written before the run, 2026-12-24 evening)
The target was changed to few examples or unseen situations. Same layer as RULE_second_form.md, no change to its formula. Same 410 dialogues, frozen Qwen3.5-2B, layer 12. These dialogues were already used for screening, so a pass here is only a reason to continue, not a final result.

Every method picks its own regularisation by 4-fold cross-validation inside its training sample (4 values each). PCA is fitted on training-side text without labels. Swapped examples are added for every rival.
Rivals: (a) ordinary head on mean sentence endings per speaker; (b) ordinary head on mean of all words per speaker; (c) polite-ending counts alone; (d) b plus counts.

Test 1: 32, 64, 128 training dialogues, 20 random splits, 110 test dialogues each. Score: accuracy averaged over the three sizes.
Test 2: train on the shorter half (by number of sentences), test on the longer half.
Pass test 1 if the layer beats EVERY rival by at least 3 points with the 95% interval above 0 (bootstrap over dialogues), and with 300 training dialogues is at most 2 points behind the best rival.
Pass test 2 under the same 3-point and interval condition.
Continue if either test passes. If both fail, drop the layer for good.
