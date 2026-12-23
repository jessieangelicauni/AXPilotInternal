"""Short CPU integration check with pinned real Qwen weights, not a benchmark."""

import argparse
import copy
import gc
import json
from pathlib import Path
import torch
from korean_decision.qwen import QwenBackbone, QwenDecisionModel, load_qwen3
from korean_decision.prompts import tokenize_choices
from korean_decision.model import decision_loss
from korean_decision.training import (
    atomic_json,
    cpu_tree,
    load_checkpoint,
    load_model_weights,
)
from korean_decision.resources import parameter_report


# Membuat head baru pada salinan bobot asli agar setiap varian mulai dari sumber yang sama.
def make_model(encoder, variant):
    torch.manual_seed(42)
    base = QwenBackbone(
        copy.deepcopy(encoder.backbone),
        encoder.config,
        copy.deepcopy(encoder.provenance),
    )
    return QwenDecisionModel(
        base, variant=variant, head_rank=8, lora_rank=8, lora_alpha=16
    )


# Memeriksa loader, alignment Korea, backward, dan penyimpanan adapter pada bobot asli.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/pretrained_cpu_check")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.threads < 1:
        parser.error("threads must be positive")
    folder = Path(arguments.output)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("use a new output folder")
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(arguments.threads)
    print(
        "Loading pinned real Qwen3-0.6B on CPU; weights download may be about 1.2 GB.",
        flush=True,
    )
    encoder, tokenizer = load_qwen3(
        load_dtype="float32",
        max_length=128,
        gradient_checkpointing=True,
        local_files_only=arguments.local_files_only,
    )
    batch = tokenize_choices(
        tokenizer,
        ["민수는 학교에 가지 않았다.", "민수는 학교에 갔다."],
        ["민수는 학교에 갔습니까?"] * 2,
        [["예", "아니요"]] * 2,
        max_length=128,
    )
    assert tokenizer.is_fast
    assert (batch["segment_ids"] > 0).any(-1).all()
    targets = torch.tensor([1, 0])
    results = {}
    for variant in ["baseline", "adapter", "local", "past", "future", "loreft"]:
        print("Checking real CPU variant: " + variant, flush=True)
        try:
            model = make_model(encoder, variant)
            counts = parameter_report(model)
            optimizer = torch.optim.AdamW(
                [value for value in model.parameters() if value.requires_grad], lr=1e-4
            )
            losses = []
            model.train()
            for index in range(2):
                one = {
                    key: (value[index : index + 1] if key != "label_ids" else value)
                    for key, value in batch.items()
                }
                optimizer.zero_grad(set_to_none=True)
                loss = decision_loss(model(**one), targets[index : index + 1])
                loss.backward()
                for name, value in model.named_parameters():
                    if value.requires_grad and (
                        value.grad is None or not torch.isfinite(value.grad).all()
                    ):
                        raise FloatingPointError("invalid gradient: " + name)
                    if not value.requires_grad and value.grad is not None:
                        raise RuntimeError("frozen base received gradients")
                torch.nn.utils.clip_grad_norm_(
                    [value for value in model.parameters() if value.requires_grad],
                    1.0,
                    error_if_nonfinite=True,
                )
                optimizer.step()
                losses.append(float(loss.detach()))
                loss = loss.detach()
            model.eval()
            with torch.no_grad():
                before = model(**batch).logits.detach().clone()
            weights, kind = model.checkpoint_state()
            assert kind == "trainable_only"
            path = folder / f"{variant}.pt"
            torch.save(
                dict(
                    format_version=4,
                    weights_kind=kind,
                    model=cpu_tree(weights),
                    experiment=dict(backbone=model.encoder.provenance),
                ),
                path,
            )
            del model, optimizer, weights
            gc.collect()
            restored = make_model(encoder, variant).eval()
            load_model_weights(restored, load_checkpoint(path))
            with torch.no_grad():
                after = restored(**batch).logits
            torch.testing.assert_close(before, after, rtol=0, atol=0)
            results[variant] = dict(
                status="passed",
                training_steps=2,
                losses=losses,
                parameters=counts,
                adapter_reload_exact=True,
            )
            del restored
            gc.collect()
            print(
                variant
                + ": real pretrained forward/backward and fresh adapter reload passed",
                flush=True,
            )
        except Exception as error:
            results[variant] = dict(status="failed", error=repr(error))
            print(variant + ": FAILED " + repr(error), flush=True)
        atomic_json(
            folder / "report.json",
            dict(
                pretrained_model_executed=True,
                device="cpu",
                load_dtype="float32",
                prompt_length=batch["input_ids"].shape[1],
                examples=2,
                gpu_measured=False,
                research_performance=False,
                backbone=encoder.provenance,
                variants=results,
            ),
        )
    if any(value["status"] != "passed" for value in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
