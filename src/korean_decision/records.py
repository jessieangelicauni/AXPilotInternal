"""Versionable JSONL decisions and exact/group leakage guards."""

import hashlib
import json
from pathlib import Path
import unicodedata


# Membuat penanda dari isi input agar contoh yang sama dapat ditemukan meskipun ID-nya
# berbeda.
def text_signature(row):
    normalize = lambda answer_text: " ".join(
        unicodedata.normalize("NFC", answer_text).split()
    )
    payload = [
        normalize(row["state"]),
        normalize(row["question"]),
        [normalize(answer_text) for answer_text in row["options"]],
    ]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


# Memeriksa struktur, teks, label, dan pasangan data agar contoh yang salah ditolak
# sebelum training.
def validate_records(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("nonempty list of decision records required")
    ids, pair_groups, targets_by_text = set(), {}, {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each record must be an object")
        for key in ("id", "group_id", "source", "split", "state", "question"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"nonempty {key} required")
        if row["id"] in ids:
            raise ValueError("duplicate record ID")
        ids.add(row["id"])
        options = row.get("options")
        if (
            not isinstance(options, list)
            or len(options) < 2
            or any(
                not isinstance(answer_text, str) or not answer_text.strip()
                for answer_text in options
            )
        ):
            raise ValueError("at least two nonempty options required")
        if len(set(options)) != len(options):
            raise ValueError(
                "duplicate candidate strings require an explicit separate protocol"
            )
        if type(row.get("target")) is not int or not 0 <= row["target"] < len(options):
            raise ValueError("target must identify a present candidate")
        if "human_verified" in row and type(row["human_verified"]) is not bool:
            raise ValueError("human_verified must be bool when present")
        signature = text_signature(row)
        if signature in targets_by_text and targets_by_text[signature] != row["target"]:
            raise ValueError("identical input has conflicting targets")
        targets_by_text[signature] = row["target"]
        if row.get("human_verified") is False:
            raise ValueError("unreviewed data cannot be used")
        if "pair_id" in row:
            if not isinstance(row["pair_id"], str) or not row["pair_id"]:
                raise ValueError("pair_id must be nonempty")
            group = (row["group_id"], row["split"])
            if row["pair_id"] in pair_groups and pair_groups[row["pair_id"]] != group:
                raise ValueError("contrast pair crosses groups/splits")
            pair_groups[row["pair_id"]] = group
    # JSON serialization also rejects nonfinite numeric metadata.
    json.dumps(rows, ensure_ascii=False, sort_keys=True, allow_nan=False)


# Membaca file JSONL dan memastikan semua baris berada pada split yang diminta.
def read_records(path, *, split):
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    validate_records(rows)
    if any(row["split"] != split for row in rows):
        raise ValueError(f"{path}: every record must have split={split}")
    return rows


# Mencatat ID, grup, isi teks, dan sidik jari tiap split sambil menolak kebocoran
# antarbagian data.
def manifest(partitions):
    seen = {key: set() for key in ("ids", "groups", "texts")}
    result = {}
    for split, rows in partitions.items():
        validate_records(rows)
        if any(row["split"] != split for row in rows):
            raise ValueError("partition name and row split disagree")
        fields = dict(
            ids={row["id"] for row in rows},
            groups={row["group_id"] for row in rows},
            texts={text_signature(row) for row in rows},
        )
        for key, values in fields.items():
            if seen[key] & values:
                raise ValueError(f"cross-partition leakage in {key}")
            seen[key].update(values)
        digest = hashlib.sha256(
            json.dumps(
                rows, ensure_ascii=False, sort_keys=True, allow_nan=False
            ).encode("utf-8")
        ).hexdigest()
        result[split] = dict(
            count=len(rows),
            digest=digest,
            sources=sorted({row["source"] for row in rows}),
            **{key: sorted(values) for key, values in fields.items()},
        )
    return result


# Menolak data evaluasi yang berbagi ID, grup, atau isi input dengan data yang sudah
# dipakai sebelumnya.
def reject_overlap(rows, previous):
    """Check evaluation/calibration against IDs/groups/texts saved at training."""
    fields = dict(
        ids={row["id"] for row in rows},
        groups={row["group_id"] for row in rows},
        texts={text_signature(row) for row in rows},
    )
    for part in previous.values():
        for key, values in fields.items():
            if values & set(part[key]):
                raise ValueError(f"evaluation leakage in {key}")
