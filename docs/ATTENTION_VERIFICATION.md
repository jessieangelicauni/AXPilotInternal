# FFN and Sigmoid Attention Classifier: actual verification

Executed on this checkout with PyTorch 2.13.0+cpu.

## Final executed checks

- Full suite: `python -m pytest -q`.
- Result: **153 passed, 3 skipped, 34 warnings in 30.52 seconds**.
- Component suite: `python -m pytest tests/test_attention.py -q`.
- Result: **38 passed in 14.99 seconds**.
- Two skipped tests require opt-in real dataset caches. One requires opt-in
  pretrained Qwen weights. No skipped test is counted as a pass.
- Warnings are upstream WordPiece tokenizer deprecations.

## Naming-only numerical check

Captured original tensors before the rename and loaded identical weights under
the canonical FFN/attention names. Seven configurations were compared:
Linear Classifier, MLP Classifier, Attention Pooling Classifier, Bottleneck FFN
with Auxiliary Supervision, and the full classifier with learned/uniform/shifted
attention.

**Logits, probabilities, total loss, and every parameter gradient were exactly
identical: maximum difference 0.0, with zero absolute and relative tolerances.**
This is a computational check, not evidence of Korean-language performance.
The local reference tensors and report are ignored under artifacts/naming_check.

## Synthetic execution

Executed `python examples/attention_synthetic.py` successfully:
- Random tiny Qwen; batch 2, length 16, hidden size 32, FFN size 32.
- Total model parameters: 19,862; trainable head parameters: 6,438.
- Parameter tensor storage: 79,448 bytes.
- Total loss: 3.113369941711426.
- Finite gradients, frozen backbone, optimizer step, and checkpoint roundtrip passed.
- Checkpoint format: attention-head-v1.
- Default FP32 head with BF16 tiny backbone passed a dedicated unit test.
- A separate instantiated head with hidden size 1024, FFN size 32, and 3 classes
  contains **77,862 parameters**. This is not the complete Qwen parameter count.

The checkpoint and report are ignored under artifacts/attention_smoke.
Head-only checkpoints do not resume optimizer/RNG state.

## Documentation and manuscript

- Canonical names are recorded in TERMINOLOGY.md and match code attributes.
- No previous architecture API identifiers remain in tracked source guidance.
- Historical notebook code cells remain unchanged; their first Markdown cell
  identifies the current architecture and points to the new commands.
- Manuscript static checks passed: IEEE two-column format, 147 abstract words,
  five keywords, resolved citations/labels, and at least five cited journal articles.
- Tectonic compiled a four-page PDF. All pages were visually inspected.
- PDF text checks found no unresolved citations or references.
- TeX reported underfull bibliography boxes and a nonfatal Fontconfig message.
  No overfull boxes were reported. These are distinct from test failures.
- PDF and Overleaf package use the current FFN and sigmoid attention names.

No Korean benchmark training, native-reviewed annotation, accuracy improvement,
probability calibration result, RTX 5050 measurement, or pretrained 8 GB fit has
been established. No unresolved failure is known in the executed paths.
