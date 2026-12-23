"""Build one Qwen model for the core study."""

from .training import TrainConfig, seed_everything
from .prompts import tokenize_choices
from .qwen import load_qwen3, QwenDecisionModel, QWEN_CHECKPOINT, QWEN_REVISION


# Membuat model Qwen yang dipilih tanpa fallback ke backbone atau format prototipe lama.
def construct(experiment, *, local_files_only=False):
    if not isinstance(experiment, dict) or set(experiment) != {"model", "training"}:
        raise ValueError("experiment must contain exactly model and training")
    settings = experiment["model"]
    allowed = {
        "backbone",
        "checkpoint",
        "revision",
        "variant",
        "update_type",
        "max_length",
        "gradient_checkpointing",
        "load_dtype",
        "lora_rank",
        "lora_alpha",
    }
    if set(settings) - allowed:
        raise ValueError(
            "unknown model setting; old prototype configs are not supported"
        )
    if settings.get("backbone", "qwen3") != "qwen3":
        raise ValueError("this study only supports Qwen3")
    training = TrainConfig(**experiment["training"])
    seed_everything(training.seed)
    encoder, tokenizer = load_qwen3(
        checkpoint=settings.get("checkpoint", QWEN_CHECKPOINT),
        revision=settings.get("revision", QWEN_REVISION),
        local_files_only=local_files_only,
        max_length=settings.get("max_length", 512),
        gradient_checkpointing=settings.get("gradient_checkpointing", True),
        load_dtype=settings.get("load_dtype", "bfloat16"),
    )
    model = QwenDecisionModel(
        encoder,
        variant=settings.get("variant", "gated"),
        update_type=settings.get("update_type", "projection"),
        lora_rank=settings.get("lora_rank", 8),
        lora_alpha=settings.get("lora_alpha", 16),
    )

    # Mengubah seluruh bagian contoh menjadi satu prompt agar Qwen hanya dipanggil sekali.
    def make_batch(rows):
        return tokenize_choices(
            tokenizer,
            [row["state"] for row in rows],
            [row["question"] for row in rows],
            [row["options"] for row in rows],
            max_length=model.config.max_length,
        )

    return model, make_batch, training
