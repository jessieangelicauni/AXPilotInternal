# Can a systematic correction of the Korean memory recover the loss? (written before the run)
No training. Qwen3.5-0.8B, MMLU/MMMLU pairs not used in the swap run. Attention memory stays Korean; only the Gated DeltaNet memory changes:
KE full English memory (reference); NORM Korean memory rescaled per head to the English size; SPEC Korean directions with English singular values;
OFF Korean memory plus the mean English-Korean difference learned on 40 other pairs (equals the published constant state offset).
Measure: log loss after one temperature per condition, and accuracy.
A correction is worth building if NORM or SPEC recovers at least half of KE's log-loss gain with its 95% interval above 0. These use the true English
size/spectrum, so they are upper bounds. If only OFF passes, the published state-offset method already covers it. If none passes, the loss is
question-specific content, and correcting the memory after reading is dropped.

# Result: FAILED, correction after reading is dropped (n = 271)
Log-loss gain: KE +0.082 (.044 to .118); NORM -0.003; SPEC 0.000 (-.006 to .006); OFF -0.006 (-.022 to .010).
