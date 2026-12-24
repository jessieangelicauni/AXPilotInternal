"""Word-memory study in order: speed, tune, seal, train, test, summary. Every step can be resumed."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import torch
import transformers
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from korean_decision.split_test import encode_item, make_item
from korean_decision.study import (
    StudyModel, calibrate, compare, load_run, predict, save_atomic, split_rows, task_loss, train_run)

KLUE = ("klue/klue", "349481ec73fff722f88e0453ca05c77a447d967c")
KOBEST = ("skt/kobest_v1", "a5ea15e3ac77ed694b79f6204eb31889a2ba989f")
TRAIN = {"ynat": (*KLUE, "ynat/train-00000-of-00001.parquet"), **{
    t: (*KOBEST, f"{t}/train.jsonl") for t in ("boolq", "wic", "copa")}}
TEST = {"ynat": (*KLUE, "ynat/validation-00000-of-00001.parquet"), **{
    t: (*KOBEST, f"{t}/test.jsonl") for t in ("boolq", "wic", "copa")}}
FILES = ["config.json", "*.safetensors", "*.safetensors.index.json", "tokenizer*.json", "vocab.json", "merges.txt"]


# Mengunduh satu file sumber pada revisi tetap.
def read_rows(source):
    repo, revision, name = source
    path = Path(hf_hub_download(repo, name, repo_type="dataset", revision=revision))
    if path.suffix == ".parquet":
        import pyarrow.parquet

        return pyarrow.parquet.read_table(path).to_pylist()
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class Study:
    # Menyatukan config, folder hasil, dan catatan jam agar batas dua hari dapat ditegakkan.
    def __init__(self, arguments):
        self.config = json.loads(Path(arguments.config).read_text(encoding="utf-8"))
        self.folder, self.device = Path(arguments.run_dir), arguments.device
        self.folder.mkdir(parents=True, exist_ok=True)
        self.hash = hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest()
        self.tokenizers = {k: AutoTokenizer.from_pretrained(self.source(k), local_files_only=True)
                           for k in ("main", "attention")}
        self.parts = None

    # Menyediakan snapshot bobot yang dipin.
    def source(self, key):
        item = self.config[key]
        return snapshot_download(item["name"], revision=item["revision"], allow_patterns=FILES)

    # Menyiapkan pembagian data yang sama untuk semua arm.
    def data(self, part):
        if self.parts is None:
            tokenizers = list(self.tokenizers.values())
            splits = [split_rows(t, read_rows(TRAIN[t]), tokenizers, self.config) for t in self.config["tasks"]]
            self.parts = {p: [row for s in splits for row in s[p]] for p in ("train", "selection", "calibration")}
        return self.parts[part]

    # Membuat model baru untuk satu arm; urutan arm tidak memengaruhi bobot awal.
    def model(self, name):
        arm = self.config["arms"][name]
        base, info = AutoModelForCausalLM.from_pretrained(
            self.source(arm["model"]), dtype=getattr(torch, self.config["dtype"]), output_loading_info=True)
        if info["missing_keys"] or info["mismatched_keys"]:
            raise RuntimeError("incomplete weights: " + str(info))
        return StudyModel(base.to(self.device), self.tokenizers[arm["model"]], arm, self.config)

    # Menolak pekerjaan baru setelah batas jam total terlampaui.
    def charge(self, label, seconds):
        path = self.folder / "hours.json"
        ledger = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        if seconds:
            ledger.append(dict(label=label, seconds=seconds))
            save_atomic(ledger, path)
        used = sum(row["seconds"] for row in ledger) / 3600
        if used >= self.config["limit_hours"]:
            raise SystemExit(f"study limit reached: {used:.1f} of {self.config['limit_hours']} hours")
        return used

    # Menjalankan fungsi dan mencatat seluruh waktunya, termasuk pemuatan model.
    def timed(self, label, work):
        self.charge(label, 0)
        started = time.perf_counter()
        try:
            return work()
        finally:
            self.charge(label, time.perf_counter() - started)

    # Mengukur langkah training nyata per arm dan memproyeksikan jam seluruh studi.
    def speed(self):
        items, rows = self.data("train"), {}
        for name in self.config["arms"]:
            model = self.model(name)
            if self.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            folder = self.folder / "speed" / name
            # Langkah awal lebih lambat; hanya langkah berikutnya yang dihitung.
            warm = train_run(model, items, seed=1, learning_rate=1e-4, folder=folder / "warm", config=self.config, max_steps=5)
            full = train_run(model, items, seed=1, learning_rate=1e-4, folder=folder / "timed", config=self.config, max_steps=30)
            started = time.perf_counter()
            predict(model, self.data("selection")[:40], limit=self.config["max_tokens"],
                    batch_size=self.config["batch_size"], split_seed=1)
            rows[name] = dict(seconds_per_step=full["seconds"] / full["steps"], warm_steps=warm["steps"],
                              seconds_per_test_item=(time.perf_counter() - started) / 40,
                              peak_gib=torch.cuda.max_memory_reserved() / 2**30 if self.device == "cuda" else None)
            del model
            if self.device == "cuda":
                torch.cuda.empty_cache()
        steps = self.config["epochs"] * -(-len(items) // self.config["batch_size"])
        tuning = self.config["tuning"]
        train = sum(rows[a]["seconds_per_step"] * steps * len(s) for a, s in self.config["seeds"].items())
        train += sum(rows[a]["seconds_per_step"] * steps * tuning["fraction"] * len(tuning["learning_rates"])
                     for a in tuning["arms"])
        # Sekitar 5.700 contoh tes, teks normal dan re-split, untuk setiap run.
        test = sum(rows[a]["seconds_per_test_item"] * 2 * 5700 * len(s) for a, s in self.config["seeds"].items())
        report = dict(arms=rows, training_hours=train / 3600, test_hours=test / 3600,
                      total_hours=(train + test) / 3600, limit_hours=self.config["limit_hours"],
                      fits=(train + test) / 3600 < 0.8 * self.config["limit_hours"])
        save_atomic(report, self.folder / "speed.json")
        print(json.dumps(report, indent=2))
        if not report["fits"]:
            print("Projected time leaves under 20% reserve. Lower train_items for every arm before tuning.")

    # Memberi setiap arm jumlah percobaan yang sama dan memilih dari log loss selection.
    def tune(self):
        tuning, results = self.config["tuning"], {}
        for name in tuning["arms"]:
            for rate in tuning["learning_rates"]:
                folder = self.folder / "tune" / name / str(rate)
                if not (folder / "selection.json").exists():
                    def work():
                        model = self.model(name)
                        train_run(model, self.data("train"), seed=tuning["seed"], learning_rate=rate, folder=folder,
                                  config=self.config, fraction=tuning["fraction"])
                        rows = self.data("selection")
                        logits = predict(model, rows, limit=self.config["max_tokens"], batch_size=self.config["batch_size"])
                        save_atomic(dict(loss=task_loss(rows, logits)), folder / "selection.json")
                    self.timed(f"tune {name} {rate}", work)
                results.setdefault(name, {})[str(rate)] = json.loads((folder / "selection.json").read_text())["loss"]
        chosen = {name: float(min(rates, key=rates.get)) for name, rates in results.items()}
        for name, origin in tuning["copy"].items():
            chosen[name] = chosen[origin]
        save_atomic(dict(losses=results, chosen=chosen), self.folder / "tuning.json")
        print(json.dumps(chosen, indent=2))

    # Mengunci config dan learning rate; tes tidak dapat dibuka tanpa berkas ini.
    def seal(self):
        path = self.folder / "sealed.json"
        if path.exists():
            raise SystemExit("already sealed")
        chosen = json.loads((self.folder / "tuning.json").read_text())["chosen"]
        save_atomic(dict(config=self.hash, learning_rates=chosen, sealed_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                         torch=torch.__version__, transformers=transformers.__version__, platform=platform.platform(),
                         gpu=torch.cuda.get_device_name() if self.device == "cuda" else None), path)

    # Memeriksa segel sebelum run konfirmasi atau pembukaan data tes.
    def sealed(self):
        path = self.folder / "sealed.json"
        if not path.exists():
            raise SystemExit("run 'tune' and 'seal' first")
        value = json.loads(path.read_text())
        if value["config"] != self.hash:
            raise SystemExit("config changed after sealing")
        return value

    # Mendaftar semua run konfirmasi dengan arm berselang-seling agar perubahan suhu GPU tidak memihak.
    def runs(self):
        seeds = self.config["seeds"]
        return [(a, s) for n in range(max(map(len, seeds.values()))) for a, v in seeds.items() for s in v[n : n + 1]]

    # Melatih seluruh arm dan seed konfirmasi.
    def train(self):
        rates = self.sealed()["learning_rates"]
        for name, seed in self.runs():
            folder = self.folder / "confirm" / name / str(seed)
            if not (folder / "train.json").exists():
                self.timed(f"train {name} {seed}", lambda: train_run(
                    self.model(name), self.data("train"), seed=seed, learning_rate=rates[name],
                    folder=folder, config=self.config))
            print(name, seed, "trained", flush=True)

    # Membuka tes sekali per run setelah semua training selesai.
    def test(self):
        self.sealed()
        missing = [r for r in self.runs() if not (self.folder / "confirm" / r[0] / str(r[1]) / "train.json").exists()]
        if missing:
            raise SystemExit(f"{len(missing)} runs are not trained yet")
        items, skipped = [], {}
        for task in self.config["tasks"]:
            rows, chosen = read_rows(TEST[task]), []
            order = sorted(range(len(rows)), key=lambda n: hashlib.sha256(f"test-{task}-{n}".encode()).hexdigest())
            for index in order:
                item = make_item(task, rows[index])
                if len(set(item[2])) != len(item[2]) or not all(
                        encode_item(t, item, self.config["test_max_tokens"]) for t in self.tokenizers.values()):
                    skipped.setdefault(task, []).append(index)
                    continue
                chosen.append((task, index, item))
                if len(chosen) == self.config["test_items"].get(task, len(rows)):
                    break
            items += chosen
        save_atomic(dict(skipped=skipped, used=[(t, i) for t, i, _ in items]), self.folder / "test_items.json")
        for name, seed in self.runs():
            folder = self.folder / "confirm" / name / str(seed)
            if (folder / "test.json").exists():
                continue

            def work():
                model = self.model(name)
                load_run(model, folder)
                size, limit = self.config["batch_size"], self.config["test_max_tokens"]
                rows = self.data("calibration")
                heat = calibrate(rows, predict(model, rows, limit=limit, batch_size=size))
                clean = predict(model, items, limit=limit, batch_size=size)
                split = predict(model, items, limit=limit, batch_size=size, split_seed=self.config["test_resplit_seed"])
                save_atomic(dict(temperature=heat, clean=clean, resplit=split,
                                 labels=[item[3] for _, _, item in items], tasks=[t for t, _, _ in items]),
                            folder / "test.json")
            self.timed(f"test {name} {seed}", work)
            print(name, seed, "tested", flush=True)

    # Membangun semua angka utama dari prediksi tersimpan.
    def summary(self):
        self.sealed()
        import numpy

        scores = {}
        for name, seeds in self.config["seeds"].items():
            for seed in seeds:
                saved = json.loads((self.folder / "confirm" / name / str(seed) / "test.json").read_text())
                for view in ("clean", "resplit"):
                    per = {}
                    for task, label, row in zip(saved["tasks"], saved["labels"], saved[view]):
                        p = (torch.tensor(row, dtype=torch.float64) / saved["temperature"][task]).log_softmax(-1)
                        loss, right = per.setdefault(task, ([], []))
                        loss.append(-float(p[label]))
                        right.append(float(int(p.argmax()) == label))
                    for task, (loss, right) in per.items():
                        scores.setdefault((name, view, "loss"), {}).setdefault(task, []).append(loss)
                        scores.setdefault((name, view, "accuracy"), {}).setdefault(task, []).append(right)
        average = lambda key: float(numpy.mean([numpy.mean(v) for v in scores[key].values()]))
        table = {name: {f"{v}_{m}": average((name, v, m)) for v in ("clean", "resplit") for m in ("loss", "accuracy")}
                 for name in self.config["seeds"]}

        # Memasangkan seed yang sama; arm dengan tiga seed dibandingkan pada tiga seed itu.
        def paired(first, second, view, measure):
            a, b = scores[first, view, measure], scores[second, view, measure]
            count = min(len(next(iter(a.values()))), len(next(iter(b.values()))))
            return compare({t: v[:count] for t, v in a.items()}, {t: v[:count] for t, v in b.items()},
                           self.config["bootstrap_draws"])

        tests = {
            "primary: word_memory - control, re-split loss": paired("word_memory", "control", "resplit", "loss"),
            "beats augmentation: word_memory - augment, re-split loss": paired("word_memory", "augment", "resplit", "loss"),
            "real boundaries: word_memory - scrambled, re-split loss": paired("word_memory", "scrambled", "resplit", "loss"),
            "guardrail: word_memory - control, clean accuracy": paired("word_memory", "control", "clean", "accuracy"),
        }
        values = list(tests.values())
        passed = dict(primary=values[0]["interval95"][1] < 0, augmentation=values[1]["interval95"][1] < 0,
                      boundaries=values[2]["interval95"][1] < 0,
                      guardrail=values[3]["interval95"][0] > -self.config["guardrail_points"] / 100)
        report = dict(arms=table, comparisons=tests, passed=passed, hours=self.charge("", 0))
        save_atomic(report, self.folder / "summary.json")
        print(json.dumps(report, indent=2))


# Menjalankan satu langkah; CUDA yang tidak tersedia dihentikan, bukan diganti CPU.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["speed", "tune", "seal", "train", "test", "summary"])
    parser.add_argument("--config", default="configs/study.json")
    parser.add_argument("--run-dir", default="runs/word_memory")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    arguments = parser.parse_args()
    if arguments.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; pass --device cpu only for diagnostics")
    # Arah yang gagal uji awal tidak boleh memakai dua hari GPU tanpa keputusan sadar.
    stopped = json.loads(Path(arguments.config).read_text(encoding="utf-8")).get("stopped")
    if stopped and arguments.step != "speed":
        raise SystemExit("study stopped: " + stopped)
    getattr(Study(arguments), arguments.step)()


if __name__ == "__main__":
    main()
