"""Measure the readout head's inference effect conditional on a trained backbone."""

import argparse
import gc
import json
from pathlib import Path
import torch
from torch.nn import functional as functions
from korean_decision.runner import construct
from korean_decision.training import load_checkpoint, load_model_weights, atomic_json
from korean_decision.records import read_records, manifest
from korean_decision.evaluation import metrics


# Menghitung perbedaan dengan dan tanpa head dari forward backbone yang sama.
def check_one(folder, variant, rows):
    checkpoint = load_checkpoint(folder / variant / "best.pt")
    if manifest({"selection": rows})["selection"] != checkpoint["data"]["selection"]:
        raise ValueError("selection differs from the training checkpoint")
    spec = checkpoint["experiment"]["spec"]
    model, make_batch, _ = construct(spec, local_files_only=True)
    load_model_weights(model, checkpoint)
    model.eval()
    captured = {}

    # Menyimpan fitur encoder sebelum head agar perbandingan tidak memerlukan forward kedua.
    def capture_tokens(module, inputs, output):
        captured["tokens"] = output.detach()

    handle = model.encoder.register_forward_hook(capture_tokens)
    before_scores, after_scores, targets = [], [], []
    effects = []
    try:
        with torch.inference_mode():
            for start in range(0, len(rows), 4):
                examples = rows[start : start + 4]
                batch = make_batch(examples)
                result = model(**batch, return_diagnostics=True)
                positions = result.diagnostics["last_positions"]
                original = captured["tokens"][
                    torch.arange(len(examples)), positions
                ].float()
                answer_weights = (
                    model.encoder.backbone.get_input_embeddings()
                    .weight.index_select(0, batch["label_ids"])
                    .float()
                )
                plain = functions.linear(original, answer_weights)
                changed = result.diagnostics["features"][:, 0].float()
                for index, row in enumerate(examples):
                    valid = batch["candidate_mask"][index]
                    old = plain[index, valid]
                    new = result.logits[index, valid]
                    change = (changed[index] - original[index]).norm()
                    effects.append(
                        dict(
                            id=row["id"],
                            without_head_prediction=int(old.argmax()),
                            with_head_prediction=int(new.argmax()),
                            relative_feature_change=float(
                                change / original[index].norm().clamp_min(1e-8)
                            ),
                            gate=float(
                                result.diagnostics["feature_gate_values"][index, 0]
                            ),
                        )
                    )
                    before_scores.append(old.tolist())
                    after_scores.append(new.tolist())
                    targets.append(row["target"])
        gates = torch.tensor([row["gate"] for row in effects])
        relative = torch.tensor([row["relative_feature_change"] for row in effects])
        return dict(
            without_head=metrics(before_scores, targets),
            with_head=metrics(after_scores, targets),
            changed_answers=sum(
                row["without_head_prediction"] != row["with_head_prediction"]
                for row in effects
            ),
            mean_relative_feature_change=float(relative.mean()),
            gate_mean=float(gates.mean()),
            gate_std=float(gates.std(unbiased=False)),
            examples=effects,
            limitation="Inference ablation conditional on the jointly trained backbone; does not remove possible training-time co-adaptation.",
        )
    finally:
        handle.remove()
        del model
        gc.collect()


# Menilai head pada selection pilot tanpa melatih ulang atau menyentuh test.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/cpu_sentineg_pilot")
    arguments = parser.parse_args()
    torch.set_num_threads(4)
    folder = Path(arguments.run_dir)
    rows = read_records(folder / "selection.jsonl", split="selection")
    report = dict(selection_only=True, research_conclusions=False, variants={})
    for variant in ["adapter", "local", "past", "future", "loreft"]:
        print("Checking trained head effect: " + variant, flush=True)
        result = check_one(folder, variant, rows)
        report["variants"][variant] = result
        atomic_json(folder / "head_effect.json", report)
        print(
            f'{variant}: changed {result["changed_answers"]}/{len(rows)} answers; mean relative feature change {result["mean_relative_feature_change"]:.6f}',
            flush=True,
        )


if __name__ == "__main__":
    main()
