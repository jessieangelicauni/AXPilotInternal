"""Folders and settings that every experiment shares."""
import json
from pathlib import Path

PROJECT_FOLDER = Path(__file__).resolve().parents[2]
CONFIG_FOLDER = PROJECT_FOLDER / "configs"
RUNS_FOLDER = PROJECT_FOLDER / "runs"  # New runs are written here. Git ignores this folder.
RESULTS_FOLDER = PROJECT_FOLDER / "results"  # The published results of the paper.


def read_json(file):
    return json.loads(Path(file).read_text(encoding="utf-8"))


def write_json(file, content, indent=None):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(content, indent=indent), encoding="utf-8")


def read_config(name):
    return read_json(CONFIG_FOLDER / f"{name}.json")


TRAINING_SETTINGS = read_config("training_settings")
MODELS = read_config("models")
