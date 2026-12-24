# FFN and Sigmoid Attention Classifier verification

Final combined suite: **153 passed, 3 skipped, 34 upstream warnings in 30.52 seconds**.
The FFN and Sigmoid Attention implementation and executed checks are recorded in
[ATTENTION_VERIFICATION.md](docs/ATTENTION_VERIFICATION.md).
The report below preserves verification records from before the FFN and Sigmoid Attention prototype.

# Actual verification: context-direction design

## Latest full suite

Executed with RUN_DATA_TESTS=1, DATA_TEST_CACHE pointing to the existing official-data cache, and RUN_QWEN_TESTS=1:

**80 passed, zero skipped, 26 upstream tokenizer deprecation warnings in 125.05 seconds.**

The suite includes official cached KLUE/SentiNeg conversion, tiny Qwen correctness tests, and cached real Qwen3-0.6B forward/backward. Thunder remains tested with schema fixtures because access to real files is pending.

## CPU end-to-end diagnostic

Executed python scripts/check_cpu.py.
All six variants passed: baseline, adapter, local, past, future, loreft.
Each completed partial training at two steps, exact workflow resume to eight steps/two epochs, calibration, separate synthetic test, and answer-order diagnostics.
Each also completed forward timing and two optimizer updates at lengths 32, 128, and 256 using small random Qwen weights.
Evidence: artifacts/cpu_check/report.json.
These scores and timings are diagnostic, not research results.

## Real pretrained CPU integration

Executed python scripts/check_pretrained_cpu.py.
Pinned official Qwen3-0.6B weights and the real fast tokenizer were loaded in FP32 on CPU.
All six variants completed two optimizer steps on two short Korean diagnostic examples, checked all trainable gradients for finiteness, and verified frozen base gradients remained absent.
Adapters were saved and loaded into fresh model instances. Their logits matched exactly after reload.
The joint prompt length was 48 tokens.
Evidence: artifacts/pretrained_cpu_check/report.json and per-variant adapter checkpoints.

The loader reported lm_head.weight as unexpected for a decoder-only Qwen3Model. This key is deliberately excluded because the scorer uses tied embedding rows. The actual checkpoint's output and embedding tensors were compared and were exactly equal. Other unexpected keys are still rejected.
The 26 tokenizer warnings are deprecation warnings from upstream test-tokenizer implementation, not failed assertions.

No NaN/Inf or functional failure was observed in these executed scenarios. This is not a proof of bug-free behavior for all inputs or environments.

## Verified model sizes

Executed scripts/count_parameters.py on the pinned official config using meta-device shapes:
- baseline: 597,196,800 total / 1,146,880 trainable.
- adapter: 597,229,568 / 1,179,648.
- local: 597,229,577 / 1,179,657.
- past: 597,229,585 / 1,179,665.
- future: 597,229,585 / 1,179,665.
- loreft: 597,229,584 / 1,179,664.
The real FP32 CPU integration confirmed these counts.
Past and future have exactly the same 32,785-parameter head budget. LoReFT has one fewer head parameter; plain adapter has seventeen fewer.

## Design and static checks

Checkpoint format 4 and design version 3 reject previous designs.
Tests cover segment-boundary means versus a loop reference, future-token access, identity initialization, shared past/future initialization, parameter budgets, LoReFT operator/orthogonality, padding, and finite gradients.
Forty-two Python files passed syntax and function-purpose comment checks. GPU-notebook code cells passed syntax checks; the notebook itself has not been executed on GPU.
The manuscript has a 158-word abstract, five keywords, eight journal metadata entries, and nineteen resolved references.
Local Tectonic compilation succeeded to a five-page PDF. First and last pages were visually inspected. No unresolved citations or [?] were found. Minor spacing warnings and float-placement limitations remain.
The built-in editor compiler was unavailable; a local compiler was used.

## Remaining research work

No full-dataset pretrained training, multi-seed benchmark comparison, reviewed Korean construction annotation, real Thunder conversion, or RTX 5050 measurement has been completed.
The short CPU integration does not establish accuracy, convergence, GPU fit, novelty, or publication acceptance.
The LoReFT operator control uses QR, identity initialization, final-vector placement, and the same LoRA protocol; it is not a full reproduction of the original paper.
Current changes are local to the cloned repository and have not been pushed.


## Completed real-data CPU pilot

Executed scripts/run_cpu_pilot.py with official prepared SentiNeg source data.
All six variants completed one epoch, eight optimizer updates, and a partial/resume check on the same balanced, group-preserving 64 train / 64 selection sample, seed 42.
All variants except LoReFT scored 54/64 (84.375%); LoReFT scored 55/64 (85.9375%). Future did not change any class predictions relative to baseline, past, local, or ordinary adapter.
Executed scripts/check_head_effect.py. Bypassing future head on its own trained backbone changed zero class predictions; NLL changed from 0.439837 to 0.434867.
Executed three targeted pilot tests: group sampling, whole-group budget, and aligned paired counts. All passed.
The earlier full neural/integration suite remains 80 passed; it was not rerun for the reporting-only additions.
Full pilot details and limitations: docs/PILOT_RESULTS.md. Test and calibration were not evaluated. These are selection-only exploratory results, not a novelty or significance claim.

## Latest full suite and frozen-head diagnostic

Executed the complete suite again with RUN_DATA_TESTS=1, cached official data, and RUN_QWEN_TESTS=1: **86 passed, zero skipped, 29 upstream tokenizer deprecation warnings in 169.37 seconds**. This supersedes the earlier 80-test suite count. Three new pilot tests and three frozen-feature tests are included.

Executed scripts/run_frozen_heads.py, scripts/repeat_frozen_heads.py, and scripts/summarize_frozen_heads.py. One fixed real Qwen+LoRA checkpoint supplied a shared 30.8 MiB CPU feature cache. Five head seeds per variant completed 20 epochs/160 updates each. Source/cache identity checks passed. These are 25 head fits on one backbone, not five full pipeline seeds.

Future best-selection accuracy averaged 93.75% versus past 92.50%, but last-epoch means were 92.8125% versus 93.4375%. The direction effect is not consistent. No independent test or calibration evaluation was performed. Details: docs/FROZEN_HEAD_RESULTS.md.

## Full-model replay and final artifact checks

Executed scripts/verify_frozen_heads.py for the five best seed-42 heads. Each reproduced all 64 selection class predictions when attached to the full real Qwen+LoRA model. Maximum absolute logit difference across variants was 0.000002384185791015625. Source adapter weights remained exactly unchanged. This checks cached-versus-full inference for the first head seed, not every repeated seed. Evidence: runs/frozen_sentineg_heads/full_model_replay.json.

All 53 Python files passed syntax parsing, function-purpose comment presence checks, and Black formatting. Notebook code cells passed syntax parsing; GPU execution remains pending. Updated manuscript static checks passed (158-word abstract, five keywords, nineteen resolved references). Local Tectonic compiled the updated five-page PDF; first and last pages were visually checked. No unresolved [?] citations were found. Underfull spacing warnings remain. The built-in compiler remained unavailable because Windows setup was incomplete.

No NaN/Inf or failed assertion was observed in the executed frozen-head runs and the 86-test suite. The target GPU memory fit and full-data research conclusions remain unverified. No latest changes were pushed.

## Active empirical-efficiency study

Focus is now frozen-original-Qwen heads versus LoRA, without an architecture-novelty claim. docs/EMPIRICAL_STUDY.md specifies the new protocol; the earlier direction-gate sections record past development only.

Executed scripts/run_efficiency_pilot.py from original pinned Qwen weights, lora_rank=0. Verified zero LoRA modules and zero trainable backbone parameters. All three heads (linear, ordinary adapter, LoReFT operator control) completed 20 epochs/160 updates on 64 train/64 selection examples. Baseline feature replay, finite gradients, identity initialization, best-file restoration, and source/cache checks passed. No test or calibration evaluation. Evidence: runs/efficiency_original_qwen/report.json and docs/EFFICIENCY_PILOT.md.

Executed the complete suite after adding the zero-LoRA route and linear classifier, with RUN_DATA_TESTS=1, official data cache, and RUN_QWEN_TESTS=1: **89 passed, zero skipped, 32 upstream tokenizer deprecation warnings in 131.79 seconds**. The first targeted attempt had two failures caused by incorrect fixture unpacking in the new tests; fixed before this successful full run.

Pilot timings are diagnostic only: pytest ran concurrently on this CPU, and measured phase subtotals exclude data preparation, cache reload, and baseline evaluation. They cannot support a controlled speedup claim. Full-data head early stopping/resume, a final linear-head evaluator, integrated cost/memory profiling, and the updated benchmark notebook remain work to complete. No RTX 5050 memory fit or test-performance conclusion is claimed.

The empirical manuscript passed static checks: 164-word abstract, five keywords, eight journal metadata entries, nineteen resolved references. Local Tectonic compiled a four-page PDF. First and last pages were visually inspected; no unresolved [?] citations were found. Updated Overleaf zip was generated. Minor underfull text-spacing warnings remain. All 55 Python files parsed, had function-purpose comments present, and passed Black; git diff --check passed.

## Full-data execution started, not completed

Implemented src/korean_decision/empirical.py, scripts/run_efficiency_study.py, scripts/study_status.py, scripts/summarize_efficiency_study.py, and notebooks/Empirical_Efficiency.ipynb. Details and measurement limitations: docs/FULL_DATA_RUN.md.

Executed all prepared-source conversion for KLUE from the official offline cache. Full train/selection/calibration length audits passed for both SentiNeg and KLUE without truncation or removal. Executed the full prelaunch suite: **96 passed, zero skipped, 34 upstream warnings in 126.93 seconds**. Then executed the latest eight targeted empirical tests: **8 passed, three upstream warnings in 26.73 seconds**, including one additional driver integration test not collected in the earlier full suite. These overlapping suite counts are not additive.

Launched the actual 56-training-run, two-task CPU study with four threads. Initial PID 171868; live status is runs/full_efficiency_cpu/status.json. Initial observation confirmed fitting feature chunks were being produced. This is an active run, not completed full-data evidence. Final calibration/test remains locked until selection is sealed. No test scores or speedup claims are available from the full study yet. No latest changes have been pushed.

Post-launch checks: all 60 Python files parsed, function-purpose comments were present, and Black passed. The new empirical notebook code cells parsed; the notebook has not been executed end-to-end. Updated manuscript compiled locally to four pages with no unresolved citations; Overleaf package regenerated. git diff --check passed. Benchmark source snapshot saved under runs/full_efficiency_cpu/source_snapshot with checksums for 22 files.

Latest observed full-data progress: CPU process 171868 active, SentiNeg fitting features 408/3,328, zero of 56 training trials completed, selection not sealed and final test not evaluated. This observation is a point-in-time status, not a completed result.

## Active frozen-feature training-size implementation

The old long LoRA run was stopped by user request at 1,792 saved fitting features and zero completed training trials. It remains stopped. No new full benchmark was launched by this implementation turn.

Active runner now trains only linear, ordinary adapter and LoReFT operator heads on original frozen Qwen. Four nominal train fractions (10/25/50/100%), five matched seeds, tuning only on the smallest fraction, 120 selected fits plus twelve extra tuning trials. Original readout is evaluated once per task. Old LoRA runner/status/summary are preserved under research/archive and are not the active CLI.

Executed initial targeted tests: 17 passed. An initial full suite passed 106 tests. A subsequent full rerun found two Windows PermissionError failures during atomic checkpoint replacement (104 passed). Added bounded retry for recognized Windows access/sharing errors, retaining old checkpoint on failure, with three unit tests for transient locks, persistent errors, and non-Windows permission errors.

Latest executed full suite, with RUN_DATA_TESTS=1 and RUN_QWEN_TESTS=1 plus official local caches: **109 passed, zero skipped, 36 upstream tokenizer deprecation warnings in 96.32 seconds**. This is the final suite after the checkpoint fix and reporting corrections. Tests cover nested whole-group mixed-label subsets, deterministic membership, full-data coverage, explicit LoRA rejection, unchanged selection, exact partial/resume weights, sealed final evaluation, trained-head replay through full inputs, final summary and learning-curve export, and rerun without retraining. Complete synthetic-study test uses small random Qwen weights; it is not a pretrained full-data research result.

Executed subset audit on all prepared train rows for both real datasets and seeds 42–46. Every 100% subset equals all prepared train. Seed-42 counts: SentiNeg 293/732/1464/2928; KLUE 2000/5001/10000/20000. Full audit: artifacts/frozen_subset_audit.json. Train fractions exclude fixed full selection/calibration label overhead, explicitly stated in protocol and manuscript.

Updated configs/frozen_study.json, src/korean_decision/subsets.py, CLI runner/status/summary, active notebook, PRD, protocol, laptop instructions, and IEEE manuscript. Summary includes sensitivity excluding tuning seed, all unique head-trial costs, probability metrics, actual training-size ranges, and standalone SVG/PNG learning curves. GPU performance, runtime target below one day, and full-data findings remain unverified.

Manuscript static checks passed: 171-word abstract, five keywords, eight journal metadata entries, twenty resolved references. Added the official ACL 2023 linear-classifier reference; it studies bag-of-words and is not presented as evidence directly about Korean Qwen features. Local Tectonic compiled the updated four-page PDF; minor underfull spacing warnings remain. Sources, PDF and Overleaf package are updated.

Final artifact checks: 68 Python files including archived scripts parsed, function-purpose comments were present, and Black passed. Active notebook code cells parsed; notebook has not been run as a real full benchmark. First and last pages of the four-page PDF and the synthetic learning-curve output were visually inspected. Plot axes use a full accuracy scale and nonnegative NLL without numerical offset. No unresolved citations were found. Updated Overleaf zip generated. git diff --check passed. New long benchmark was not started.

## Selection-only screening implementation

Implemented configs/screening.json, src/korean_decision/screening.py, screening_report.py, scripts/run_screening.py, screening_status.py, summarize_screening.py, and notebooks/Screening.ipynb. Shared fitting moved into head_training.py so screening does not call the final benchmark runner. Benchmark retains the same public train_trial/cache_identity imports for compatibility with its tested workflow.

Default screening: two datasets, linear versus adapter, nominal train fractions 10% and 100%, seeds 42–44, fixed LR 0.001, ten-epoch cap, patience three, FP32. Only prepared train/selection are opened. No temperature fitting, final cache, final-model seal, or calibration/test evaluation. Original data preparation still constructs all official splits and checks origin overlap; that is separate from screening evaluation.

Executed the complete suite with RUN_DATA_TESTS=1 and RUN_QWEN_TESTS=1, using official local caches: **121 passed, zero skipped, 37 upstream tokenizer warnings in 220.48 seconds**. The screening integration test runs all 24 small synthetic conditions, summary, paired alignment, and rerun without retraining, with held-out access and final evaluators patched to fail. These are tiny random-weight functional tests, not actual SentiNeg/KLUE model findings. Early targeted failures found a missing import during helper extraction and a test-fixture import-order leak; both were fixed before the successful full suite.

README, NEXT_STEPS, laptop instructions and manuscript now direct users to screening first. Full benchmark notebook is clearly labelled separately. Manuscript static checks passed (171-word abstract, five keywords, twenty resolved references); local Tectonic compiled a four-page PDF. First/last pages were visually checked; no unresolved citations. Minor underfull spacing warnings remain. Overleaf zip updated.

All 75 Python files including archives parsed and had function-purpose comments; Black passed. Both active notebook code-cell sets parsed. CLI --help ran successfully. No long research process remains active in this workspace, and no real-data/GPU screening was launched. GPU fit, runtime and research quality remain unverified.

After strengthening the held-out guard across pathlib.Path.open, builtins.open, and io.open, executed the screening tests again: **12 passed, one upstream tokenizer warning in 125.54 seconds**. This overlaps the 121-test full suite and is not additive. Final evaluation/temperature functions are also patched to fail within the screening test, with original functions restored before benchmark tests. The latest checks still run only tiny synthetic weights/data; real-data screening remains pending.
