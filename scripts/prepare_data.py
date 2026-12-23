"""Download and prepare one named dataset, or all three. Paths are relative."""

import argparse
import json
from pathlib import Path
from korean_decision.data import (
    load_sources,
    load_data,
    make_data,
    save_data,
    check_saved_data,
)


# Menyiapkan dataset yang dipilih, memakai ulang hasil yang valid, dan melaporkan sumber
# yang gagal diakses.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=["klue", "thunder", "sentineg", "all"], required=True
    )
    parser.add_argument("--output", default="data")
    parser.add_argument("--cache", default="artifacts/data_cache")
    parser.add_argument("--sources", default="configs/data_sources.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline", action="store_true")
    arguments = parser.parse_args()
    if arguments.seed < 0:
        parser.error("--seed must be nonnegative")
    sources = load_sources(arguments.sources)
    names = list(sources) if arguments.dataset == "all" else [arguments.dataset]
    report = []
    for name in names:
        source = sources[name]
        folder = Path(arguments.output) / source["folder"]
        try:
            if (folder / "data_info.json").exists():
                mode = "origin_clean" if name == "sentineg" else None
                info = check_saved_data(folder, source, arguments.seed, mode)
                reused = True
            else:
                data, files = load_data(
                    source, cache=arguments.cache, offline=arguments.offline
                )
                parts, unused, references, info = make_data(
                    name,
                    data,
                    source,
                    seed=arguments.seed,
                )
                info["source_files"] = files
                save_data(folder, parts, unused, references, info)
                reused = False
            config = json.loads(
                Path("configs/rtx5050_qwen.json").read_text(encoding="utf-8")
            )
            # Dynamic padding still uses actual lengths. This is a cap, not fixed padding.
            config["model"]["max_length"] = 512
            if not (folder / "run_config.json").exists():
                (folder / "run_config.json").write_text(
                    json.dumps(config, indent=2) + "\n", encoding="utf-8"
                )
            result = dict(
                dataset=name,
                status="ready",
                folder=str(folder),
                counts=info["counts"],
                unused=info["unused_count"],
                source_origin_overlap=info["source_origin_overlap"],
                reused=reused,
            )
        except Exception as error:
            status = (
                "access_required" if isinstance(error, PermissionError) else "failed"
            )
            result = dict(dataset=name, status=status, error=str(error))
        report.append(result)
        print(json.dumps(result, ensure_ascii=True))
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "prepare_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if any(item["status"] != "ready" for item in report):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
