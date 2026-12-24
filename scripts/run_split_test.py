"""Run the no-training stop test. Resumable; use --task to run tasks in parallel processes."""

import argparse
import json
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from korean_decision.split_test import SplitProbe, choose_items, judge

DATA = {
    "ynat": ("klue/klue", "349481ec73fff722f88e0453ca05c77a447d967c", "ynat/train-00000-of-00001.parquet"),
    "nli": ("klue/klue", "349481ec73fff722f88e0453ca05c77a447d967c", "nli/train-00000-of-00001.parquet"),
    "boolq": ("skt/kobest_v1", "a5ea15e3ac77ed694b79f6204eb31889a2ba989f", "boolq/train.jsonl"),
    "wic": ("skt/kobest_v1", "a5ea15e3ac77ed694b79f6204eb31889a2ba989f", "wic/train.jsonl"),
    "copa": ("skt/kobest_v1", "a5ea15e3ac77ed694b79f6204eb31889a2ba989f", "copa/train.jsonl"),
}
FILES = ["config.json", "*.safetensors", "*.safetensors.index.json", "tokenizer*.json", "vocab.json", "merges.txt"]


# Membaca file train resmi pada revisi tetap, atau dari folder lokal yang disediakan.
def load_rows(task, folder):
    repo, revision, name = DATA[task]
    if folder:
        path = Path(folder) / (task + Path(name).suffix)
    else:
        path = Path(hf_hub_download(repo, name, repo_type="dataset", revision=revision))
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    import pyarrow.parquet

    return pyarrow.parquet.read_table(path).to_pylist()


# Memuat bobot asli dengan presisi yang sama untuk kedua model; gate memori tetap FP32.
def load_probe(source, folder, hybrid, device, dtype):
    path = str(Path(folder) / source["name"].split("/")[1]) if folder else snapshot_download(
        source["name"], revision=source["revision"], allow_patterns=FILES)
    model, info = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype), output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError("incomplete weights: " + str(info))
    return SplitProbe(model.to(device), AutoTokenizer.from_pretrained(path), hybrid)


# Menjalankan contoh yang belum selesai, lalu menilai jika semua task sudah lengkap.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/split_test.json")
    parser.add_argument("--run-dir", default="runs/split_test")
    parser.add_argument("--task", action="append")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--models", help="local folder with both model folders")
    parser.add_argument("--data", help="local folder with the train files")
    parser.add_argument("--judge-only", action="store_true")
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    config = json.loads(Path(arguments.config).read_text(encoding="utf-8"))
    folder = Path(arguments.run_dir)
    folder.mkdir(parents=True, exist_ok=True)
    if not arguments.judge_only:
        probes = {name: load_probe(config[name], arguments.models, name == "hybrid", arguments.device,
                                   config["dtype"])
                  for name in ("hybrid", "attention")}
        for task in arguments.task or config["tasks"]:
            path = folder / (task + ".jsonl")
            done = len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0
            items = choose_items(load_rows(task, arguments.data), task, [p.tokenizer for p in probes.values()],
                                 config["items_per_task"], config["max_tokens"], config["item_seed"])
            with path.open("a", encoding="utf-8") as stream:
                for index, item in items[done:]:
                    record = {"task": task, "row": index, "label": item[3]}
                    for name, probe in probes.items():
                        record[name] = probe.run(item, config["max_tokens"], config["resplit_seeds"], config["resplit_rate"])
                    stream.write(json.dumps(record) + "\n")
                    stream.flush()
            print(task, "complete", flush=True)
    paths = [folder / (task + ".jsonl") for task in config["tasks"]]
    records = [json.loads(line) for p in paths if p.exists() for line in p.read_text(encoding="utf-8").splitlines()]
    if len(records) == config["items_per_task"] * len(config["tasks"]):
        report = judge(records, config)
        (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
