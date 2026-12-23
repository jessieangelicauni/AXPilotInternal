"""Run the small train/selection-only screening, never the final benchmark."""

import argparse
from pathlib import Path
import torch
from korean_decision.screening import read_settings, run_screening


# Menjalankan screening dengan folder khusus agar tidak tercampur hasil benchmark final.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/screening.json")
    parser.add_argument("--run-dir", default="runs/screening_cpu")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--recover-stale-lock", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    data = Path(args.data_root)
    run_screening(
        args.run_dir,
        dict(sentineg=data / "kobest_sentineg", klue=data / "klue_nli"),
        read_settings(args.config),
        args.device,
        recover=args.recover_stale_lock,
    )


if __name__ == "__main__":
    main()
