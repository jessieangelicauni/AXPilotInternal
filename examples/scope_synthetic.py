"""Offline mechanics check; random tiny Qwen is not a language benchmark."""

import argparse
import json
import time
import sys
from pathlib import Path

# Memakai kode checkout ini meskipun instalasi editable menunjuk folder proyek lain.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from transformers import Qwen3Config, Qwen3Model
from korean_decision.qwen import QwenBackbone, config_from_qwen, load_qwen3
from korean_decision.scope_head import ScopeConfig, ScopeHead, scope_parameter_count
from korean_decision.scope_model import ScopeDecisionModel
from korean_decision.scope_loss import scope_loss
from korean_decision.scope_checkpoint import save_scope_head, load_scope_head


# Memeriksa forward/backward dan melaporkan penggunaan memori yang benar-benar diukur.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--length", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; no GPU fit claim can be made")
    if args.hidden_size < 8 or args.hidden_size % 4 or args.length < 4 or args.batch_size < 1:
        parser.error("hidden-size must be a multiple of 4 >=8; length >=4; batch-size >=1")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    qwen_config = Qwen3Config(vocab_size=128, hidden_size=args.hidden_size,
        intermediate_size=2 * args.hidden_size, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=args.hidden_size // 4,
        max_position_embeddings=args.length, pad_token_id=0,
        bos_token_id=1, eos_token_id=2, tie_word_embeddings=True, attention_dropout=0.0)
    encoder = QwenBackbone(Qwen3Model(qwen_config),
        config_from_qwen(qwen_config, max_length=args.length))
    if args.pretrained:
        encoder, _ = load_qwen3(max_length=args.length, gradient_checkpointing=False,
            local_files_only=args.local_files_only,
            load_dtype="bfloat16" if device.type == "cuda" else "float32")
    config = ScopeConfig(encoder.config.hidden_size, 3, min(32, encoder.config.hidden_size))
    model = ScopeDecisionModel(encoder, config).to(device).train()
    inputs = torch.randint(3, 128, (args.batch_size, args.length), device=device)
    mask = torch.ones_like(inputs, dtype=torch.bool)
    labels = torch.arange(args.batch_size, device=device) % 3
    # Target buatan ini hanya menguji aliran tensor, bukan anotasi linguistik.
    cue = torch.zeros_like(inputs)
    cue[:, 1] = 1
    predicate = torch.zeros_like(inputs)
    predicate[:, 2] = 1
    scopes = torch.full((args.batch_size, args.length, args.length), -100,
                        dtype=torch.long, device=device)
    scopes[:, 1, :] = 0
    scopes[:, 1, 2] = 1
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=1e-3)
    output = model(inputs, mask, mask)
    loss, parts = scope_loss(output, labels, mask, cue_targets=cue,
                            predicate_targets=predicate, scope_targets=scopes)
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if parameter.grad is None or not torch.isfinite(parameter.grad).all().item():
                raise RuntimeError("missing or invalid gradient: " + name)
        elif parameter.grad is not None:
            raise RuntimeError("frozen backbone received a gradient: " + name)
    optimizer.step()
    model.eval()
    with torch.no_grad():
        features = model.encoder(inputs, mask)
        expected = model.head(features, mask).logits
    backbone_id = encoder.provenance.get("checkpoint", "random-tiny-qwen")
    revision = encoder.provenance.get("revision") or "diagnostic-only"
    save_scope_head(model.head, "artifacts/scope_smoke/head.pt",
                    backbone_id=backbone_id, revision=revision)
    loaded = load_scope_head("artifacts/scope_smoke/head.pt",
                    backbone_id=backbone_id, revision=revision).to(device)
    with torch.no_grad():
        torch.testing.assert_close(expected, loaded(features, mask).logits)
    if device.type == "cuda":
        torch.cuda.synchronize()
    parameter_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    head_parameters = sum(p.numel() for p in model.head.parameters())
    if head_parameters != scope_parameter_count(config):
        raise RuntimeError("parameter count formula differs")
    reference = ScopeHead(ScopeConfig(1024, 3, 32))
    variants = {name: sum(p.numel() for p in ScopeHead(config, name).parameters())
                for name in ("linear", "mlp", "attention", "auxiliary", "scope")}
    report = {
        "diagnostic_only": True, "device": str(device),
        "random_tiny_backbone": not args.pretrained, "backbone_id": backbone_id,
        "batch_size": args.batch_size, "length": args.length, "head_parameters": head_parameters,
        "head_parameters_at_hidden_1024_relation_32": sum(p.numel() for p in reference.parameters()),
        "variant_parameters": variants,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "parameter_bytes": parameter_bytes,
        "loss": float(loss.detach()), "loss_parts": {k: float(v.detach()) for k, v in parts.items()},
        "checkpoint_roundtrip": "passed", "finite_gradients": "passed",
        "seconds": time.perf_counter() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else None,
        "within_8gib_pytorch_reservation": (
            torch.cuda.max_memory_reserved() <= 8 * 1024 ** 3
            if device.type == "cuda" and args.pretrained else None),
        "pretrained_8gb_fit": (
            "see measured reservation; driver and other processes are excluded"
            if device.type == "cuda" and args.pretrained
            else "not measured on a pretrained CUDA model"),
    }
    Path("artifacts/scope_smoke/report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
