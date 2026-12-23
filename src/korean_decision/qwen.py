"""Qwen3 joint-prompt decisions in PyTorch; never calls generate()."""

from dataclasses import asdict
from pathlib import Path
import math
import re
import torch
from torch import nn
from torch.nn import functional as functions
from transformers import AutoTokenizer, Qwen3Model
from huggingface_hub import snapshot_download
from .config import ModelConfig
from .controls import SimpleAdapter, LoReFTControl
from .feature_update import GatedAdapter, validate_inputs
from .lora import LoRALinear, add_lora
from .model import DecisionOutput
from .validation import tokens, shape, finite, masked_softmax

QWEN_CHECKPOINT = "Qwen/Qwen3-0.6B"
QWEN_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


# Menyalin ukuran Qwen ke config proyek tanpa mengubah arsitektur pretrained.
def config_from_qwen(hf_config, max_length=512, pad_token_id=None):
    if hf_config.model_type != "qwen3":
        raise ValueError("this loader requires a Qwen3 model")
    if (
        type(max_length) is not int
        or not 2 <= max_length <= hf_config.max_position_embeddings
    ):
        raise ValueError("invalid Qwen prompt length")
    if not hf_config.tie_word_embeddings:
        raise ValueError("restricted scoring requires tied input/output embeddings")
    if pad_token_id is None:
        pad_token_id = hf_config.pad_token_id
    if pad_token_id is None:
        pad_token_id = hf_config.eos_token_id
    return ModelConfig(
        vocab_size=hf_config.vocab_size,
        hidden_size=hf_config.hidden_size,
        num_layers=hf_config.num_hidden_layers,
        num_heads=hf_config.num_attention_heads,
        intermediate_size=hf_config.intermediate_size,
        max_length=max_length,
        num_features=1,
        pad_token_id=pad_token_id,
        dropout=hf_config.attention_dropout,
    )


class QwenBackbone(nn.Module):
    # Menyimpan decoder Qwen dan asal bobotnya agar model utama dapat memakai loader yang sama.
    def __init__(self, backbone, config, provenance=None):
        super().__init__()
        if not isinstance(backbone, Qwen3Model):
            raise TypeError("backbone must be Qwen3Model")
        expected = config_from_qwen(
            backbone.config, config.max_length, config.pad_token_id
        )
        if asdict(config) != asdict(expected):
            raise ValueError("Qwen dimensions and project config differ")
        self.backbone = backbone
        self.config = config
        self.provenance = provenance or {"initialization": "random_test_only"}

    # Membaca seluruh prompt sekali dengan causal attention tanpa membuat cache generasi.
    def forward(self, input_ids, attention_mask):
        tokens(input_ids, attention_mask, self.config, "Qwen prompt")
        if input_ids.device != self.backbone.get_input_embeddings().weight.device:
            raise ValueError("Qwen and inputs must share a device")
        positions = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
        output = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask.long(),
            position_ids=positions,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        output = output.masked_fill(~attention_mask.unsqueeze(-1), 0)
        shape(output, (*input_ids.shape, self.config.hidden_size), "Qwen features")
        finite(output, "Qwen features", self.config.check_finite)
        return output


# Memuat bobot dan tokenizer Qwen dari commit tetap tanpa mengganti kegagalan dengan bobot acak.
def load_qwen3(
    *,
    checkpoint=QWEN_CHECKPOINT,
    revision=QWEN_REVISION,
    cache_dir="artifacts/hf_cache",
    local_files_only=False,
    max_length=512,
    gradient_checkpointing=True,
    load_dtype="bfloat16",
):
    if not isinstance(checkpoint, str) or not checkpoint.strip():
        raise ValueError("checkpoint must be nonempty text")
    local = Path(checkpoint).is_dir()
    if not local and (
        not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision)
    ):
        raise ValueError("remote Qwen revision must be a full commit hash")
    if type(local_files_only) is not bool or type(gradient_checkpointing) is not bool:
        raise TypeError("loader switches must be bool")
    if load_dtype not in ("float32", "bfloat16", "float16"):
        raise ValueError("unsupported Qwen load dtype")
    source = checkpoint
    if not local:
        source = snapshot_download(
            repo_id=checkpoint,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            allow_patterns=[
                "config.json",
                "*.safetensors",
                "*.safetensors.index.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
                "merges.txt",
                "special_tokens_map.json",
                "added_tokens.json",
            ],
        )
        if Path(source).name != revision:
            raise RuntimeError("resolved Qwen revision does not match")
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    backbone, info = Qwen3Model.from_pretrained(
        source,
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=getattr(torch, load_dtype),
        attn_implementation="eager",
        output_loading_info=True,
    )
    if (
        info.get("missing_keys")
        or info.get("mismatched_keys")
        or info.get("error_msgs")
    ):
        raise RuntimeError("incomplete Qwen load: " + str(info))
    if any(key != "lm_head.weight" for key in info.get("unexpected_keys", [])):
        raise RuntimeError("unexpected Qwen weights: " + str(info))
    config = config_from_qwen(backbone.config, max_length, tokenizer.pad_token_id)
    if max(tokenizer.get_vocab().values()) >= config.vocab_size:
        raise ValueError("Qwen tokenizer exceeds the embedding vocabulary")
    if gradient_checkpointing:
        backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    provenance = {
        "initialization": (
            "random_local_diagnostic"
            if getattr(backbone.config, "diagnostic_random_source", False)
            else "pretrained"
        ),
        "checkpoint": checkpoint,
        "revision": None if local else revision,
        "resolved_revision": None if local else Path(source).name,
        "load_dtype": load_dtype,
        "gradient_checkpointing": gradient_checkpointing,
        "scoring": "joint prompt; final valid token; restricted tied-embedding logits",
    }
    return QwenBackbone(backbone, config, provenance), tokenizer


class QwenDecisionModel(nn.Module):
    # Menyiapkan skor pilihan langsung dan opsi feature update; LoRA menjaga bobot dasar tetap beku.
    def __init__(
        self,
        encoder,
        *,
        variant="future",
        head_rank=8,
        lora_rank=8,
        lora_alpha=16,
    ):
        super().__init__()
        if not isinstance(encoder, QwenBackbone):
            raise TypeError("QwenBackbone required")
        if variant not in ("baseline", "adapter", "local", "past", "future", "loreft"):
            raise ValueError("unknown study variant")
        if (
            type(head_rank) is not int
            or not 1 <= head_rank <= encoder.config.hidden_size // 2
        ):
            raise ValueError("invalid head rank")
        self.encoder = encoder
        self.config = encoder.config
        self.variant = variant
        self.design = dict(
            version=3,
            prompt="joint-choice-v2-segments",
            head_rank=head_rank,
            output_normalization="none",
        )
        self.lora_rank = lora_rank
        if type(lora_rank) is not int or lora_rank < 0:
            raise ValueError("LoRA rank must be a nonnegative integer")
        if lora_rank > 0:
            add_lora(self.encoder.backbone, lora_rank, lora_alpha)
        self.feature_update = None
        if variant in ("local", "past", "future"):
            self.feature_update = GatedAdapter(self.config, head_rank, variant)
        elif variant == "adapter":
            self.feature_update = SimpleAdapter(self.config, 2 * head_rank)
        elif variant == "loreft":
            self.feature_update = LoReFTControl(self.config, 2 * head_rank)
        self.register_buffer("temperature", torch.tensor(1.0))
        self.configure_training()
        self.evaluation_precision = (
            "Qwen base "
            + str(self.encoder.backbone.get_input_embeddings().weight.dtype)
            + "; FP32 restricted answer scores"
        )

    # Mengatur parameter yang dilatih tanpa membuka kembali bobot dasar saat LoRA dipakai.
    def configure_training(self):
        self.encoder.requires_grad_(False)
        for module in self.encoder.modules():
            if isinstance(module, LoRALinear):
                module.adapter_down.requires_grad_(True)
                module.adapter_up.requires_grad_(True)

    # Mengatur satu temperature positif untuk probabilitas yang sudah dikalibrasi.
    def set_temperature(self, value):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError("temperature must be positive and finite")
        self.temperature.fill_(value)

    # Menyimpan adapter dan modul tambahan saja jika bobot dasarnya dapat dimuat ulang dari sumber tetap.
    def checkpoint_state(self):
        weights = self.state_dict()
        if (
            self.encoder.provenance.get("initialization") != "pretrained"
            or self.encoder.provenance.get("revision") is None
        ):
            return weights, "full"
        trainable = {
            name
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        }
        selected = {
            name: tensor
            for name, tensor in weights.items()
            if name in trainable or name == "temperature"
        }
        return selected, "trainable_only"

    # Membaca token terakhir lalu menghitung skor A/B/C tanpa menjalankan generate().
    def forward(
        self,
        input_ids,
        attention_mask,
        segment_ids,
        candidate_mask,
        label_ids,
        *,
        return_diagnostics=False,
    ):
        tokens(input_ids, attention_mask, self.config, "Qwen input")
        batch_size, length = input_ids.shape
        if (
            not isinstance(candidate_mask, torch.Tensor)
            or candidate_mask.dtype != torch.bool
            or candidate_mask.ndim != 2
        ):
            raise TypeError("candidate_mask must be a rank-2 bool tensor")
        answer_count = candidate_mask.shape[1]
        shape(candidate_mask, (batch_size, answer_count), "candidate mask")
        if (
            not 2 <= answer_count <= 26
            or not (candidate_mask.sum(-1) >= 2).all().item()
        ):
            raise ValueError("each prompt needs 2 to 26 valid choices")
        if not isinstance(label_ids, torch.Tensor) or label_ids.dtype != torch.long:
            raise TypeError("label_ids must be a long tensor")
        shape(label_ids, (answer_count,), "choice label IDs")
        if (
            label_ids.unique().numel() != answer_count
            or (label_ids < 0).any()
            or (label_ids >= self.config.vocab_size).any()
        ):
            raise ValueError("invalid choice label IDs")
        if any(
            value.device != input_ids.device
            for value in (attention_mask, candidate_mask, label_ids)
        ):
            raise ValueError("all Qwen inputs must share a device")
        hidden = self.encoder(input_ids, attention_mask)
        positions = torch.arange(length, device=input_ids.device).expand(batch_size, -1)
        last_positions = positions.masked_fill(~attention_mask, -1).max(-1).values
        last_hidden = hidden[
            torch.arange(batch_size, device=input_ids.device), last_positions
        ]
        features = last_hidden.float().unsqueeze(1)
        validate_inputs(
            features, hidden.float(), attention_mask, segment_ids, self.config
        )
        update = None
        if self.feature_update is not None:
            update = self.feature_update(
                features, hidden.float(), attention_mask, segment_ids
            )
            features = update.features
        answer_weights = (
            self.encoder.backbone.get_input_embeddings().weight.index_select(
                0, label_ids
            )
        )
        logits = functions.linear(features[:, 0].float(), answer_weights.float())
        logits = logits.masked_fill(~candidate_mask, 0)
        shape(logits, (batch_size, answer_count), "Qwen choice scores")
        finite(logits, "Qwen choice scores")
        finite(self.temperature, "temperature")
        if self.temperature.item() <= 0:
            raise ValueError("temperature must remain positive")
        probabilities = masked_softmax(logits / self.temperature, candidate_mask)
        diagnostics = None
        if return_diagnostics:
            diagnostics = {"last_positions": last_positions, "features": features}
            if update is not None:
                diagnostics["token_weights"] = update.token_weights
                diagnostics["feature_gate_values"] = update.feature_gate_values
        return DecisionOutput(
            logits,
            probabilities,
            candidate_mask,
            probabilities.argmax(-1),
            diagnostics,
        )
