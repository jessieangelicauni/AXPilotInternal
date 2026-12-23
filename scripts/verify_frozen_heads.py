"""Replay cached-head checkpoints through the full shared Qwen baseline."""

import argparse
import json
from pathlib import Path
import torch
from korean_decision.frozen import make_head
from korean_decision.records import read_records, manifest
from korean_decision.runner import construct
from korean_decision.training import (
    load_checkpoint,
    load_model_weights,
    predict,
    atomic_json,
)
from run_frozen_heads import file_checksum


# Memeriksa skor head tersimpan terhadap forward model penuh dengan LoRA yang sama.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-dir", default="runs/cpu_sentineg_pilot")
    parser.add_argument("--head-dir", default="runs/frozen_sentineg_heads")
    arguments = parser.parse_args()
    torch.set_num_threads(4)
    pilot, folder = Path(arguments.pilot_dir), Path(arguments.head_dir)
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    path = pilot / "baseline/best.pt"
    if file_checksum(path) != report["shared_checkpoint_sha256"]:
        raise ValueError("source baseline changed")
    checkpoint = load_checkpoint(path)
    model, make_batch, _ = construct(
        checkpoint["experiment"]["spec"], local_files_only=True
    )
    load_model_weights(model, checkpoint)
    model.requires_grad_(False)
    rows = read_records(pilot / "selection.jsonl", split="selection")
    if manifest({"selection": rows})["selection"] != report["data"]["selection"]:
        raise ValueError("selection differs from the cache")
    results = {}
    for variant in ["adapter", "local", "past", "future", "loreft"]:
        state = torch.load(
            folder / variant / "best.pt", map_location="cpu", weights_only=True
        )
        if (
            state["variant"] != variant
            or state["protocol"]["cache_sha256"] != report["shared_cache_sha256"]
        ):
            raise ValueError("head source differs")
        if (
            state["protocol"]["source_checkpoint_sha256"]
            != report["shared_checkpoint_sha256"]
        ):
            raise ValueError("head used another baseline")
        head = make_head(model.config, variant, state["protocol"]["rank"])
        head.load_state_dict(state["model"], strict=True)
        model.feature_update = head
        model.variant = variant
        actual = predict(model, rows, make_batch, device="cpu", batch_size=4)
        expected = json.loads(
            (folder / variant / "best_selection.json").read_text(encoding="utf-8")
        )
        actual_by_id = {row["id"]: row for row in actual}
        max_error = 0.0
        for row in expected:
            replay = actual_by_id[row["id"]]
            torch.testing.assert_close(
                torch.tensor(replay["logits"]),
                torch.tensor(row["logits"]),
                atol=1e-4,
                rtol=1e-5,
            )
            if (
                replay["prediction"] != row["prediction"]
                or replay["target"] != row["target"]
            ):
                raise ValueError("full-model classification differs")
            max_error = max(
                max_error,
                max(abs(a - b) for a, b in zip(replay["logits"], row["logits"])),
            )
        results[variant] = dict(
            status="passed",
            examples=len(actual),
            max_logit_error=max_error,
            predictions_identical=True,
        )
        atomic_json(
            folder / "full_model_replay.json",
            dict(test_evaluated=False, variants=results),
        )
        print(
            f"{variant}: cached predictions reproduced by full Qwen on {len(rows)} selection examples",
            flush=True,
        )
    for key, value in checkpoint["model"].items():
        if not torch.equal(value, model.state_dict()[key].cpu()):
            raise RuntimeError("shared baseline weights changed")
    atomic_json(
        folder / "full_model_replay.json",
        dict(test_evaluated=False, source_unchanged=True, variants=results),
    )


if __name__ == "__main__":
    main()
