# Sign layer on real speech it never saw (written before the run, 2026-12-24 evening)
Published gap: Thunder-KoNUBench (Findings of ACL 2026) says its benchmark "does not assess how models comprehend and reason over negation in context".
Train: script-made sentences with one or two negations and dialogues with at most one (rule C_talk of the earlier study). Frozen Qwen3.5-2B, head code unchanged (GatedHead), 3 seeds, two learning rates chosen on script-made validation text.
Test: real National Assembly questions with 안 and a bare 예 or 아닙니다 (all 178 "no", 178 random "yes", seed 0). Label: the speaker's own next clause, removed from the input.
Score: mean of the accuracy on events that happened and that did not.
Pass only if the layer beats both ordinary heads by at least 5 points with the 95% interval above 0, AND is not worse than the hand rule "안 + 아닙니다 = it happened, 안 + 예 = it did not".
