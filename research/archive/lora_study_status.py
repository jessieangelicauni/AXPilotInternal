"""Read live full-study progress; never infer completion from an existing folder."""

import argparse
import json
from pathlib import Path
import torch


# Menampilkan progres cache dan trial dari bukti tersimpan tanpa mengubah eksperimen.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/full_efficiency_cpu")
    arguments = parser.parse_args()
    root = Path(arguments.run_dir)
    status_file = root / "status.json"
    if not status_file.exists():
        raise FileNotFoundError("study has not written a status file")
    status = json.loads(status_file.read_text())
    print(json.dumps(status, indent=2))
    completed = list(root.glob("*/*/lr_*/outcome.json"))
    completed = [
        p for p in completed if json.loads(p.read_text()).get("status") == "completed"
    ]
    print(f"Completed training trials: {len(completed)}/56")
    for path in sorted(root.glob("*/fit_cache/index.json")):
        index = json.loads(path.read_text())
        counts = {key: value["count"] for key, value in index["source"]["data"].items()}
        done = sum(row["examples"] for row in index["chunks"].values())
        print(
            f"{path.parent.parent.name} fitting features: {done}/{sum(counts.values())}; complete={index.get('complete',False)}"
        )
    checkpoints = list(root.glob("*/*/lr_*/last.pt"))
    if checkpoints:
        latest = max(checkpoints, key=lambda p: p.stat().st_mtime)
        item = torch.load(latest, map_location="cpu", weights_only=True)
        state = item["state"]
        print(
            f"Latest checkpoint: {latest}; epoch={state['epoch']}, update={state['global_step']}, completed={state['completed']}"
        )
    if not (root / "selected_models.json").exists():
        print("Final calibration/test evaluation has not been unlocked.")


if __name__ == "__main__":
    main()
