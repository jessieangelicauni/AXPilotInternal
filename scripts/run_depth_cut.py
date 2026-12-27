"""Is a wide hybrid model cut early a better decision model than a full small one at the same latency?

    python scripts/run_depth_cut.py run --arm wide_cut --seed 0
    python scripts/run_depth_cut.py report
Arms and the rule are in configs/depth_cut.json, data and training settings in configs/two_way.json.
"""
import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
import requests
import torch
from huggingface_hub import hf_hub_download, hf_hub_url
from safetensors.torch import save_file

import run_korean_student as student
import run_two_way as study

ROOT = Path(__file__).resolve().parents[1]
ARMS = json.loads((ROOT / "configs/depth_cut.json").read_text())["arms"]
TYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def fetch_cut(name, layers, folder, tokenizer=("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"), single=False):
    """Downloads only the embedding, the final norm and the first layers, and saves them as a smaller model."""
    if (folder / "model.safetensors").exists():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    for f in tokenizer:
        shutil.copy(hf_hub_download(name, f), folder / f)
    config = json.loads(Path(hf_hub_download(name, "config.json")).read_text())
    text = config.get("text_config", config)
    text["num_hidden_layers"] = layers
    if "layer_types" in text:
        text["layer_types"] = text["layer_types"][:layers]
    if single:  # One weight file without an index: its own header lists the tensors.
        url = hf_hub_url(name, "model.safetensors")
        read = lambda first, last: requests.get(url, headers={"Range": f"bytes={first}-{last}"}, timeout=300).content
        header = json.loads(read(8, 7 + int.from_bytes(read(0, 7), "little")))
        index = {key: "model.safetensors" for key in header if key != "__metadata__"}
    else:
        index = json.loads(Path(hf_hub_download(name, "model.safetensors.index.json")).read_text())["weight_map"]
    wanted = {}
    for key, file in index.items():
        number = re.search(r"(?:language_model|^model)\.layers\.(\d+)\.", key)
        if (number and int(number[1]) < layers) or re.search(r"(?:language_model|^model)\.(embed_tokens|norm)\.", key):
            wanted.setdefault(file, []).append(key)
    tensors, session = {}, requests.Session()

    def part(url, first, size):
        for _ in range(5):
            try:
                r = session.get(url, headers={"Range": f"bytes={first}-{first + size - 1}"}, timeout=300)
                if r.status_code == 206 and len(r.content) == size:
                    return r.content
            except requests.RequestException:
                pass
        raise RuntimeError(f"could not read {size} bytes of {url}")

    for file, keys in wanted.items():
        url = hf_hub_url(name, file)
        length = int.from_bytes(part(url, 0, 8), "little")
        header = json.loads(part(url, 8, length))
        for key in keys:
            entry = header[key]
            first, last = entry["data_offsets"]
            raw = bytearray(part(url, 8 + length + first, last - first))
            tensors[key] = torch.frombuffer(raw, dtype=TYPES[entry["dtype"]]).reshape(entry["shape"]).to(torch.bfloat16)
        print(f"{file}: {len(keys)} tensors", flush=True)
    (folder / "config.json").write_text(json.dumps(config))
    save_file(tensors, folder / "model.part", metadata={"format": "pt"})
    (folder / "model.part").rename(folder / "model.safetensors")
    return folder


def report(folder, small_file):
    files = {"small": small_file, **{f.stem.rsplit("_s", 1)[0]: f for f in sorted(folder.glob("*_s0.json"))}}
    runs = {name: json.loads(f.read_text()) for name, f in files.items()}
    first = runs["small"]
    groups = [np.flatnonzero(np.array(first["task"]) == t) for t in study.TASKS]
    rng = np.random.default_rng(0)
    draws = [g[rng.integers(0, len(g), (4000, len(g)))] for g in groups]
    right = {}
    for name, d in runs.items():
        assert d["id"] == first["id"] and d["answer"] == first["answer"]
        right[name] = np.array([np.mean([int(np.argmax(o)) == a for o in v]) for v, a in zip(d["logits"], d["answer"])])
        print(f"{name:9s} {np.mean([right[name][g].mean() for g in groups]):.3f} | "
              + " ".join(f"{t} {right[name][g].mean():.3f}" for t, g in zip(study.TASKS, groups))
              + f" | {d['training']['seconds']:.0f}s, last losses {np.mean(d['training']['losses'][-100:]):.3f}")
    for a, b in (("wide_cut", "small"), ("wide_cut", "mid"), ("mid", "small")):
        if a in right and b in right:
            v = right[a] - right[b]
            low, high = np.percentile(np.mean([v[d].mean(1) for d in draws], 0), [2.5, 97.5])
            print(f"{a} minus {b}: {np.mean([v[g].mean() for g in groups]):+.3f} ({low:+.3f} to {high:+.3f}) | "
                  + " ".join(f"{t} {v[g].mean():+.3f}" for t, g in zip(study.TASKS, groups)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["fetch", "run", "report"])
    p.add_argument("--arm", choices=[k for k in ARMS if k != "small"], default="wide_cut")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, help="for a quick check only")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out", type=Path, default=ROOT / "runs/depth_cut")
    p.add_argument("--models", type=Path, default=ROOT / "runs/cut_models")
    p.add_argument("--small", type=Path, default=ROOT / "runs/two_way/attention_s0.json")
    a = p.parse_args()
    if a.command == "report":
        return report(a.out, a.small)
    arm = ARMS[a.arm]
    folder = fetch_cut(arm["model"], arm["layers"], a.models / a.arm)
    if a.command == "fetch":
        return print(f"{folder}: {(folder / 'model.safetensors').stat().st_size / 1e9:.1f} GB")
    a.out.mkdir(parents=True, exist_ok=True)
    result_file = a.out / f"{a.arm}_s{a.seed}.json"
    if result_file.exists():
        return print(f"{result_file} exists, skipped")
    torch.manual_seed(a.seed)
    model, tokenizer, head = student.load_model(str(folder), a.device)
    assert len(model.model.layers) == arm["layers"]
    data, screen = study.load_data(tokenizer)
    if a.limit:
        data, screen = (v[::max(1, len(v) // a.limit)] for v in (data, screen))
    params, _ = student.base.add_lora(model)
    study.prepare(model, "attention")
    print(f"{a.arm}: {len(data)} training, {len(screen)} screen questions", flush=True)
    training = student.train(model, head, tokenizer, data, "label", a.seed, {}, a.device, params, a.max_steps)
    z = student.score(model, head, tokenizer, screen, a.device, 16)
    if a.device == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    result_file.write_text(json.dumps({**{k: [x[k] for x in screen] for k in ("id", "task", "answer")},
                                       "logits": z, "training": training}))
    print(f"wrote {result_file}")


if __name__ == "__main__":
    main()
