"""Download the pinned official model before running the offline benchmark."""

import argparse
from pathlib import Path
from huggingface_hub import snapshot_download
from korean_decision.qwen import QWEN_CHECKPOINT, QWEN_REVISION


# Mengunduh bobot dan tokenizer resmi ke cache relatif tanpa memuat model ke RAM.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="artifacts/hf_cache")
    parser.add_argument("--offline", action="store_true")
    arguments = parser.parse_args()
    source = snapshot_download(
        repo_id=QWEN_CHECKPOINT,
        revision=QWEN_REVISION,
        cache_dir=arguments.cache,
        local_files_only=arguments.offline,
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
    if Path(source).name != QWEN_REVISION:
        raise RuntimeError("resolved model revision differs from the study")
    print(f"Official Qwen cache ready: {source}")


if __name__ == "__main__":
    main()
