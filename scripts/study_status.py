"""Show actual progress for the frozen-feature training-size study."""

import argparse
import json
from pathlib import Path
import torch


# Membaca status dan checkpoint terakhir tanpa mengubah atau memulai eksperimen.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/frozen_data_cpu")
    args = parser.parse_args()
    root = Path(args.run_dir)
    status = json.loads((root / "status.json").read_text())
    print(json.dumps(status, indent=2))
    completed = [
        path
        for path in root.glob("*/fraction_*/*/lr_*/outcome.json")
        if json.loads(path.read_text()).get("status") == "completed"
    ]
    print(
        f"Completed unique head trials: {len(completed)}/{status.get('planned_trials','unknown')}"
    )
    for path in sorted(root.glob("*/fit_cache/index.json")):
        index = json.loads(path.read_text())
        total = sum(part["count"] for part in index["source"]["data"].values())
        done = sum(part["examples"] for part in index["chunks"].values())
        print(
            f"{path.parent.parent.name}: frozen fitting features {done}/{total}; complete={index.get('complete',False)}"
        )
    points = list(root.glob("*/fraction_*/*/lr_*/last.pt"))
    if points:
        latest = max(points, key=lambda path: path.stat().st_mtime_ns)
        state = torch.load(latest, map_location="cpu", weights_only=True)["state"]
        print(
            f"Latest checkpoint: {latest}; epoch={state['epoch']}, update={state['global_step']}"
        )
    if not (root / "selected_models.json").exists():
        print("Final calibration/test has not been unlocked.")


if __name__ == "__main__":
    main()
