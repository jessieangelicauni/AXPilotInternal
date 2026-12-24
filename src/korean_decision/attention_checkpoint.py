"""Head-only checkpoints with explicit backbone identity; no trainer resume."""

from dataclasses import asdict
from pathlib import Path
import os
import tempfile
import torch
from .attention_head import AttentionConfig, AttentionHead
from .validation import finite


# Menyimpan head secara atomik agar file lama tidak rusak jika penulisan terhenti.
def save_attention_head(head, path, *, backbone_id, revision):
    if not isinstance(head, AttentionHead):
        raise TypeError("AttentionHead required")
    if not isinstance(backbone_id, str) or not backbone_id.strip():
        raise ValueError("backbone_id must be nonempty")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("revision must be nonempty")
    weights = {name: value.detach().cpu() for name, value in head.state_dict().items()}
    for name, value in weights.items():
        finite(value, name)
    payload = {"format": "attention-head-v1", "config": asdict(head.config),
               "variant": head.variant, "attention_mode": head.attention_mode,
               "backbone_id": backbone_id, "revision": revision, "weights": weights}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


# Memuat head hanya jika identitas backbone cocok; optimizer dan training belum dilanjutkan.
def load_attention_head(path, *, backbone_id, revision):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "attention-head-v1":
        raise ValueError("unsupported checkpoint")
    if payload["backbone_id"] != backbone_id or payload["revision"] != revision:
        raise ValueError("checkpoint backbone identity differs")
    head = AttentionHead(AttentionConfig(**payload["config"]), payload["variant"], payload["attention_mode"])
    head.load_state_dict(payload["weights"], strict=True)
    for name, value in head.state_dict().items():
        finite(value, name)
    return head.eval()
