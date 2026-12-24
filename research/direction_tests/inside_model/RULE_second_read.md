# Does Korean gain from reading with a memory that already saw the whole question? (written before the run)
Reason: Korean puts the predicate last, so a left-to-right memory writes early words before knowing what is asked.
No training. Qwen3.5-0.8B, MMLU/MMMLU pairs not used in the two earlier runs, same pairs in both languages.
BASE one read. WARM second read starts from the first read's Gated DeltaNet memory, attention memory empty. REP the text simply appears twice (known prompt repetition).
Measure: log loss after one temperature per condition, and accuracy.
Worth building only if, in Korean, WARM beats BASE with the 95% interval of the log-loss gain above 0, AND the Korean gain is larger than the English
gain with its interval above 0, AND WARM is not worse than REP by more than 0.02. Otherwise dropped.

# Result: FAILED, dropped (n = 212)
WARM log-loss gain: Korean -0.012 (-.043 to .019), English -0.042 (-.103 to .022); Korean minus English +0.030 (-.022 to .079).
WARM accuracy gain: Korean +0.042 (-.033 to .118), not certain. REP (repeating the text) also gives no certain gain in either language.
