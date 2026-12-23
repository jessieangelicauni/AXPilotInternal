"""Offline Qwen mechanics example using random tiny weights, not research results."""

import json
from pathlib import Path
import torch
from transformers import BertTokenizerFast, Qwen3Config, Qwen3ForCausalLM
from korean_decision.qwen import QwenBackbone, QwenDecisionModel, config_from_qwen
from korean_decision.prompts import tokenize_choices
from korean_decision.model import decision_loss


# Membuat model kecil dan empat split buatan agar seluruh CLI dapat diuji tanpa unduhan bobot besar.
def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    folder = Path("artifacts/context_smoke")
    source = folder / "source_model"
    source.mkdir(parents=True, exist_ok=True)
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + list(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    )
    words += [
        "Read",
        "the",
        "passage",
        "and",
        "choose",
        "one",
        "answer",
        ".",
        ":",
        "Passage",
        "Question",
        "Options",
        "Answer",
        "yes",
        "no",
        "hello",
    ]
    vocabulary = source / "vocab.txt"
    vocabulary.write_text("\n".join(words), encoding="utf-8")
    tokenizer = BertTokenizerFast(str(vocabulary), do_lower_case=False)
    tokenizer.save_pretrained(source)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=256,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
        tie_word_embeddings=True,
        diagnostic_random_source=True,
    )
    reference = Qwen3ForCausalLM(config)
    reference.save_pretrained(source)
    encoder = QwenBackbone(reference.model, config_from_qwen(config, max_length=256))
    model = QwenDecisionModel(
        encoder, head_rank=2, variant="future", lora_rank=2, lora_alpha=4
    )
    batch = tokenize_choices(
        tokenizer, ["hello"], ["hello?"], [["yes", "no"]], max_length=256
    )
    loss = decision_loss(model(**batch), torch.tensor([0]))
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert (
                parameter.grad is not None and torch.isfinite(parameter.grad).all()
            ), name
    for split in ["train", "selection", "calibration", "test"]:
        rows = []
        for index in range(8 if split == "train" else 4):
            rows.append(
                dict(
                    id=f"{split}:{index}",
                    group_id=f"{split}:{index}",
                    source="random-qwen-diagnostic",
                    split=split,
                    state=f"{split} hello {index}",
                    question="hello?",
                    options=["yes", "no"],
                    target=index % 2,
                )
            )
        (folder / f"{split}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
    print(
        json.dumps(
            dict(
                status="random tiny Qwen forward/backward passed",
                loss=float(loss.detach()),
                parameters=sum(parameter.numel() for parameter in model.parameters()),
                source=str(source),
                research_performance=False,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
