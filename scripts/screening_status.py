"""Read screening progress without opening calibration or test files."""

import argparse
import json
from pathlib import Path


# Menampilkan status dan potongan cache yang benar-benar tersimpan.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/screening_cpu")
    args = parser.parse_args()
    root = Path(args.run_dir)
    status = json.loads((root / "status.json").read_text())
    if status.get("mode") != "screening_selection_only":
        raise ValueError("not a screening run")
    print(json.dumps(status, indent=2))
    done = [
        p
        for p in root.glob("*/fraction_*/*/lr_*/outcome.json")
        if json.loads(p.read_text()).get("status") == "completed"
    ]
    print(f"Completed head trials: {len(done)}/{status['planned_trials']}")
    for path in sorted(root.glob("*/fit_cache/index.json")):
        index = json.loads(path.read_text())
        total = sum(part["count"] for part in index["source"]["data"].values())
        completed = sum(part["examples"] for part in index["chunks"].values())
        print(f"{path.parent.parent.name}: fitting features {completed}/{total}")
    print(
        "Scope: train/selection only. Temperature fitting and final evaluation are not part of this runner."
    )


if __name__ == "__main__":
    main()
