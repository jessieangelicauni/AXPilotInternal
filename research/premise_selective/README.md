# Premise interventions for selective Korean NLI

This research runner tests whether a frozen classifier's response to missing or replaced premises improves the ranking of correct predictions. It keeps the original three-way labels and predictions fixed. Edited inputs provide confidence features only.

Run from the project root using the project's CUDA environment.

```powershell
.venv\Scripts\python -u research/premise_selective/run.py
```

The experiment uses the prepared KLUE split, the two frozen heads and preprocessing from `runs/kornli_confidence_validation`, the local model caches, and the LEAP dev and test files from commit `fbaf8b20ecad94de5970db3cc50b411da276694b`. The LEAP files live in `runs/premise_selective`. The runner records their checksums and the exact evaluation IDs before generating intervention scores. This workspace workflow depends on previous local experiment artifacts.

The main comparison holds the number of source labels at 600 and target labels at zero. It compares two logistic correctness probes at 50% matched coverage on the length-filtered external LEAP set. The baseline uses the original logits, predicted label, and text lengths. The other probe additionally uses the output under two premise interventions. The runner computes a bootstrap interval with legal cases as clusters. KLUE and KorNLI were used in earlier confidence experiments. Those results remain diagnostic.

Prior work established hypothesis-only NLI biases and counterfactual methods for reducing annotation artifacts. This experiment tests the incremental value of premise interventions for deciding which predictions to retain across domains. It does not establish causation or a new general counterfactual framework.

- [Hypothesis-only baselines in NLI](https://arxiv.org/abs/1805.01042)
- [Counterfactual inference in NLU](https://aclanthology.org/2022.emnlp-main.777/)
- [Selective question answering under domain shift](https://aclanthology.org/2020.acl-main.503/)
- [LEAP dataset](https://github.com/onspark/LEAP_NLI_v2.0/tree/fbaf8b20ecad94de5970db3cc50b411da276694b)

The LEAP test set is described by its authors as human-verified. Restricting input length leaves a subset of relatively short cases. This benchmark evaluates text-pair label predictions and does not assess suitability for legal practice.
