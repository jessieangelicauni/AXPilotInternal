# Scope prototype: actual verification

Executed on this checkout with PyTorch 2.13.0+cpu after integrating upstream
main at 1e8e99c. The earlier isolated implementation passed 99 tests before that
integration. The final result below covers the combined checkout.

- Final command: `python -m pytest -q`.
- Result: **153 passed, 3 skipped, 34 warnings in 50.49 seconds**.
- The new scope test module contains 38 passing test cases within that suite.
- Two skipped tests require opt-in cached real datasets; one requires opt-in real
  Qwen weights. None was treated as a passing pretrained integration.
- Warnings concern the existing upstream WordPiece tokenizer deprecation.

Executed `python examples/scope_synthetic.py` successfully after correcting the
example to import the source from this checkout rather than another editable
installation.

Actual diagnostic:
- Random tiny Qwen, batch 2, length 16, hidden size 32, relation size 32.
- Total model parameters: 19,862; trainable head parameters: 6,438.
- Parameter tensor storage: 79,448 bytes.
- Loss: 3.113369941711426; finite gradients and frozen-backbone checks passed.
- One optimizer step and head checkpoint roundtrip passed.
- Default FP32 head with BF16 tiny backbone also passed a dedicated unit test.
- A separate instantiated head at hidden size 1024, relation size 32, and 3 classes
  contains **77,862 parameters**. This is not the full Qwen parameter count.

Behavior checks include: shared annotation supervision reaching decision features,
exact forward/loss mask agreement, padding invariance, scope update reference
operations, parameter matching, mass-preserving uniform and shifted-link ablations,
partial annotation loss, strict character-offset alignment, nonfinite rejection,
one frozen encoder call, and checkpoint identity checks.

The final smoke report and head checkpoint are under `artifacts/scope_smoke/`,
which is ignored by Git. No Korean benchmark training, pretrained inference,
accuracy improvement, calibration result, RTX 5050 measurement, or 8 GB fit was
established. Head-only checkpoints do not resume optimizer/RNG state.

No unresolved test failure is known in the executed paths. Dataset annotation,
independent confirmation, and GPU resource measurements remain pending.
