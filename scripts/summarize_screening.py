"""Summarize only the selection-only screening artifacts."""

import argparse
from korean_decision.screening_report import summarize


# Mengekspor ringkasan yang jelas terpisah dari hasil benchmark final.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/screening_cpu")
    args = parser.parse_args()
    rows = summarize(args.run_dir)
    print(f"Saved {len(rows)} selection-only summary rows. No test results.")


if __name__ == "__main__":
    main()
