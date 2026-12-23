"""Count model shapes without loading pretrained weight tensors."""

import argparse
import json
from pathlib import Path
import torch
from transformers import AutoConfig, Qwen3Model
from korean_decision.qwen import QwenBackbone, QwenDecisionModel, config_from_qwen
from korean_decision.resources import parameter_report
from korean_decision.training import atomic_json


# Menghitung parameter dari config resmi pada meta device tanpa mengklaim eksekusi bobot asli.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rtx5050_qwen.json")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", default="artifacts/parameter_counts.json")
    arguments = parser.parse_args()
    settings = json.loads(Path(arguments.config).read_text(encoding="utf-8"))["model"]
    config = AutoConfig.from_pretrained(
        settings["checkpoint"],
        revision=settings.get("revision"),
        local_files_only=arguments.local_files_only,
    )
    report = dict(
        source="official config and meta-device shapes; no pretrained execution",
        variants={},
    )
    for variant in ["baseline", "adapter", "local", "past", "future", "loreft"]:
        with torch.device("meta"):
            base = Qwen3Model(config).to(dtype=getattr(torch, settings["load_dtype"]))
            encoder = QwenBackbone(
                base, config_from_qwen(config, settings["max_length"])
            )
            model = QwenDecisionModel(
                encoder,
                variant=variant,
                head_rank=settings["head_rank"],
                lora_rank=settings["lora_rank"],
                lora_alpha=settings["lora_alpha"],
            )
        report["variants"][variant] = parameter_report(model)
    atomic_json(arguments.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
