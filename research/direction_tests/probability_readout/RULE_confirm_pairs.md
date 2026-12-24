# Confirming the question-pair correction (written before the run, 2026-12-24 21:40 Jakarta)
Method: T_en minimises log loss on labelled English questions. T_ko minimises the cross-entropy between the Korean probabilities and the T_en-corrected English probabilities of the same questions. No Korean label is used.
Fit: the 1,002 question pairs already used. Test: 1,000 MMMLU Korean questions whose Korean text no model has read here yet (seed 9). All data public (MMLU, MMMLU, MIT licence).
Rivals: untouched model; T_en applied to Korean. Reference: temperature from Korean labels of the 1,002 fitting questions.
Pass on a model if (1) log loss is at least 0.03 below T_en on Korean, 95% interval below 0, and (2) it is at most 0.02 above the reference.
Main model Qwen3.5-2B. Others, same rule, with fewer questions if time requires: Qwen3.5-0.8B and one Korean-made model.
Second data set: Belebele (English and Korean reading questions). T_ko from MMLU pairs is applied unchanged; reported, and a loss against T_en there counts as a failure to transfer.
If the main model fails, stop. If only other models fail, the claim shrinks to the models that pass.
