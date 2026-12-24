"""Rebuild every table of the composition study from saved logits; trains nothing."""

import argparse
import gzip
import json
from pathlib import Path
import torch
from korean_decision.composition import held_pairs
from korean_decision.split_test import fit_temperature

GROUPS = {"text": ("composed", "matched"), "talk": ("talk_composed", "talk_matched"), "seen": ("one", "talk_one")}


# Menghitung akurasi, NLL, Brier, dan kesalahan saat keyakinan minimal 0,9.
def quality(logits, labels):
    p = torch.sigmoid(logits).clamp(1e-7, 1 - 1e-7)
    right, sure = (p > 0.5) == (labels > 0.5), torch.maximum(p, 1 - p) >= 0.9
    return dict(accuracy=float(right.double().mean()),
                nll=float(-(labels * p.log() + (1 - labels) * (1 - p).log()).mean()),
                brier=float(((p - labels) ** 2).mean()),
                sure_share=float(sure.double().mean()),
                sure_errors=float((~right[sure]).double().mean()) if sure.any() else None)


# Temperature dicocokkan pada kata kerja calibration tanpa bentuk yang disembunyikan dari training uji itu.
def calibrate(result, key, seed):
    test, _, fold = key.split("/")
    hidden = {"A": ("composed", "talk_composed"), "C_talk": ("talk_composed",), "C_text": ("composed",)}.get(test, ("talk_composed",))
    rows = result["items"]["calibration"]
    keep = [n for n, i in enumerate(rows) if i["group"] not in hidden + ("triple",)
            and not (test == "B" and i["group"] in ("composed", "matched") and i["form"] in held_pairs(int(fold)))]
    logits = torch.tensor(result["calibration"][key][seed], dtype=torch.float64)[keep]
    labels = [rows[n]["label"] for n in keep]
    # Klasifikasi biner ditulis sebagai dua logit agar memakai fungsi temperature yang sama.
    return fit_temperature([[0.0, x] for x in logits.tolist()], labels)


# Merata-ratakan setiap ukuran antar-seed untuk logit mentah dan logit yang dikalibrasi.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    arguments = parser.parse_args()
    report = {}
    for path in sorted(Path(arguments.run_dir).glob("*.json.gz")):
        result = json.loads(gzip.decompress(path.read_bytes()))
        rows = result["items"]["test"]
        labels = torch.tensor([float(i["label"]) for i in rows], dtype=torch.float64)
        for key, runs in result["logits"].items():
            test, _, fold = key.split("/")
            for part, groups in GROUPS.items():
                keep = [n for n, i in enumerate(rows) if i["group"] in groups
                        and not (test == "B" and part == "text" and i["form"] not in held_pairs(int(fold)))]
                values = []
                for seed, run in enumerate(runs):
                    logits, temperature = torch.tensor(run, dtype=torch.float64)[keep], calibrate(result, key, seed)
                    values.append(dict(raw=quality(logits, labels[keep]), calibrated=quality(logits / temperature, labels[keep]), temperature=temperature))
                table = {"temperature": sum(v["temperature"] for v in values) / len(values)}
                for version in ("raw", "calibrated"):
                    for name in values[0][version]:
                        known = [v[version][name] for v in values if v[version][name] is not None]
                        table[f"{version}_{name}"] = sum(known) / len(known) if known else None
                report.setdefault(path.name.split(".")[0], {}).setdefault(key, {})[part] = table
    output = Path(arguments.run_dir) / "calibration.json"
    output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
