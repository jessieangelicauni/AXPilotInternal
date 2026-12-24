# Is the recurrent memory where Korean accuracy is lost? (written before the run, 2026-12-24 21:50 Jakarta)
No training. Public data: the MMLU / MMMLU question pairs. Qwen3.5-2B, then 0.8B if time allows.
Read the question and options in Korean and in English separately. Then answer the same short Korean instruction from four memory mixes:
KK both memories Korean; EE both English; KE attention memory Korean + Gated DeltaNet memory English; EK attention memory English + Gated DeltaNet memory Korean.
Memory is worth changing if KE recovers at least one third of the EE - KK accuracy gap, with the 95% interval of KE - KK above 0.
If KE does not, a new Gated DeltaNet memory cannot be expected to close the gap, and the change must go elsewhere (attention layers, or the reading of words).

# Result (added after the run; exploratory, no training)
| Model | pairs | KK | EE | KE | EK | EE-KK | KE-KK (95%) | EK-KK (95%) |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-2B | 258 | .465 | .562 | .519 | .523 | .097 | .054 (.008 to .101) | .058 (.008 to .109) |
| Qwen3.5-0.8B | 238 | .336 | .454 | .391 | .395 | .118 | .055 (.004 to .105) | .059 (.000 to .118) |

Rule passed on both, narrowly. Memory is not special: the attention memory recovers as much. The swap uses the real English question, so it is an upper bound, not a method.
Tokens per Korean word explain little (2,200 pairs, logit effect per sd -0.26 to 0.00).
