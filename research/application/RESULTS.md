# Application pilot: categories that were never trained

**Cancelled on 28 December 2026, 09:55 WIB, before our cut models were run on it.** The paper is about the method, not an application. Only the pilot below exists.

Rule: `configs/application_pilot.json`. 600 messages per task, untrained models, run on a CPU. None of our cut models was tested here.

| Model | Routing, 18 categories | News topic, 7 categories | Mean |
|---|---|---|---|
| bge-m3 (embedding) | 52.0 | 40.7 | 46.3 |
| mDeBERTa NLI | 30.3 | 41.0 | 35.7 |
| Qwen3.5-2B, all layers, by letter | 39.8 | 58.7 | 49.3 |

Best rival minus reference: -2.9 (-6.2 to 0.3). The rule allowed up to +5, so the test on the laptop is prepared: `configs/application.json`.

Limits:
- This only shows that small ready-made models leave room. It does not show that our cut models are better.
- The embedding model is 12 points ahead on routing, and it is small and fast.
- Untrained letters lean towards A to D when there are 18 options.
- Results depend on the category names, and each model had one wording. Stronger rivals (Qwen3 embedding and reranker) follow on the laptop.

Published support for the need:
- BTZSC, a benchmark of zero-shot text classification (ICLR 2026), uses 22 English datasets and leaves multilingual evaluation for future work.
- Poczeta et al., Scientific Reports 2024 (10.1038/s41598-024-60697-0): call-centre classifiers need retraining as data shifts, and preparing labelled text for new campaigns is slow and costly.
