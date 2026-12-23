"""Audit complete prompts with the matching tokenizer; never loads model weights."""

import argparse
import json
from pathlib import Path
from transformers import AutoTokenizer
from korean_decision.records import read_records
from korean_decision.prompts import make_prompt, get_label_ids
from korean_decision.qwen import QWEN_CHECKPOINT, QWEN_REVISION


# Mengukur panjang prompt lengkap Qwen agar batas input tidak diuji hanya pada teks terpisah.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--include-test", action="store_true")
    arguments = parser.parse_args()
    if arguments.max_length < 2:
        parser.error("--max-length must be at least two")
    checkpoint, revision = QWEN_CHECKPOINT, QWEN_REVISION
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint,
        revision=revision,
        cache_dir="artifacts/hf_cache",
        local_files_only=arguments.local_files_only,
    )
    get_label_ids(tokenizer)
    report = dict(
        backbone="qwen3",
        checkpoint=checkpoint,
        revision=revision,
        limit=arguments.max_length,
        truncated=False,
        removed=0,
        splits={},
    )
    splits = ["train", "selection", "calibration"]
    if arguments.include_test:
        splits.append("test")
    for split in splits:
        rows = read_records(Path(arguments.data_dir) / f"{split}.jsonl", split=split)
        texts = []
        names = []
        for row in rows:
            texts.append(make_prompt(row["state"], row["question"], row["options"]))
            names.append((row["id"], "joint_prompt"))
        lengths = []
        too_long = []
        for start in range(0, len(texts), 256):
            encoded = tokenizer(
                texts[start : start + 256],
                padding=False,
                truncation=False,
                add_special_tokens=False,
            )["input_ids"]
            for number, ids in enumerate(encoded):
                lengths.append(len(ids))
                if len(ids) > arguments.max_length:
                    row_id, field = names[start + number]
                    too_long.append(dict(id=row_id, field=field, tokens=len(ids)))
        report["splits"][split] = dict(
            rows=len(rows),
            text_fields=len(texts),
            longest=max(lengths),
            over_limit=len(too_long),
            long_items=too_long,
        )
        print(
            json.dumps(
                dict(split=split, longest=max(lengths), over_limit=len(too_long))
            )
        )
    report["ready_for_model"] = all(
        part["over_limit"] == 0 for part in report["splits"].values()
    )
    target = Path(arguments.data_dir) / "length_check_qwen3.json"
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["ready_for_model"]:
        raise SystemExit("Over-length inputs found. No text was truncated or removed.")


if __name__ == "__main__":
    main()
