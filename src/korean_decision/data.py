"""Small, explicit data functions. No remote dataset code is executed."""

import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError
from .records import validate_records, manifest


# Membuat ID dari teks yang sudah dinormalkan agar teks yang sama masuk ke grup yang
# sama.
def get_text_id(text):
    # Same text gets the same group, even in another source file.
    text = unicodedata.normalize("NFC", text)
    text = " ".join(text.split())
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Menghitung sidik jari isi file agar perubahan data dapat terdeteksi.
def get_file_id(path):
    file_hash = hashlib.sha256()
    with Path(path).open("rb") as file:
        for part in iter(lambda: file.read(1024 * 1024), b""):
            file_hash.update(part)
    return file_hash.hexdigest()


# Membaca pengaturan sumber dataset dan memeriksa revision yang dipin agar sumber data
# tidak berubah diam-diam.
def load_sources(path="configs/data_sources.json"):
    sources = json.loads(Path(path).read_text(encoding="utf-8"))
    for source in sources.values():
        if not re.fullmatch("[0-9a-f]{40}", source["revision"]):
            raise ValueError("Each dataset needs a combined_model pinned revision.")
    return sources


# Membaca file JSONL atau Parquet menjadi baris data agar kedua format dapat diproses
# dengan cara yang sama.
def read_file(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows, {}
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as parquet
        except ImportError as error:
            raise ImportError(
                'Install the data extra: python -m pip install -e ".[data]"'
            ) from error
        table = parquet.read_table(path)
        info = table.schema.metadata or {}
        info = json.loads(info.get(b"huggingface", b"{}"))
        features = info.get("info", {}).get("features", {})
        return table.to_pylist(), features
    raise ValueError("Only JSONL and Parquet are supported.")


# Mengambil file dataset dari revision yang ditentukan, lalu mencatat jumlah baris dan
# sidik jarinya.
def load_data(source, *, cache="artifacts/data_cache", offline=False):
    data = {}
    files = {}
    # README records the license/provenance alongside the pinned data files.
    names = dict(source["files"])
    names["readme"] = "README.md"
    for split, name in names.items():
        try:
            path = hf_hub_download(
                source["repo"],
                name,
                repo_type="dataset",
                revision=source["revision"],
                cache_dir=cache,
                local_files_only=offline,
            )
        except GatedRepoError as error:
            raise PermissionError(
                f"Access is required for {source['repo']}. Request access on its official "
                "Hugging Face page, then log in locally. No data were substituted."
            ) from error
        # Nested files are also below the exact pinned snapshot.
        if source["revision"] not in Path(path).parts:
            raise RuntimeError("Downloaded file does not match the pinned snapshot.")
        files[split] = dict(name=name, sha256=get_file_id(path))
        if split == "readme":
            continue
        rows, features = read_file(path)
        if not rows:
            raise ValueError(f"Empty source split: {split}")
        if source["repo"] == "klue/klue":
            labels = features.get("label", {}).get("names")
            if labels != ["entailment", "neutral", "contradiction"]:
                raise ValueError(
                    "KLUE label metadata changed; check the mapping before use."
                )
        data[split] = rows
        files[split]["rows"] = len(rows)
    return data, files


# Menyusun satu contoh dalam format model beserta ID, label, lisensi, dan asal datanya.
def make_row(source, split, number, state, question, options, target, group):
    return dict(
        id=f"{source['folder']}:{split}:{number}",
        group_id=group,
        source=source["folder"],
        source_split=split,
        split=split,
        dataset_revision=source["revision"],
        dataset_license=source["license"],
        dataset_url="https://huggingface.co/datasets/" + source["repo"],
        state=state,
        question=question,
        options=options,
        target=target,
        label_origin="official source labels; no new local human review",
    )


# Mengambil kolom teks dan menolak nilai kosong agar contoh yang rusak tidak masuk ke
# model.
def get_text(item, name):
    text = item.get(name)
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{name} must be a nonempty string.")
    return text


# Mengubah premis dan hipotesis KLUE menjadi pilihan entailment, neutral, atau
# contradiction dengan label asli.
def make_klue_rows(items, source, split):
    rows = []
    for number, item in enumerate(items):
        label = item["label"]
        if type(label) is not int or label not in (0, 1, 2):
            raise ValueError("KLUE label must be integer 0, 1 or 2.")
        premise = get_text(item, "premise")
        hypothesis = get_text(item, "hypothesis")
        row = make_row(
            source,
            split,
            number,
            premise,
            "주어진 전제에 비추어 가설의 관계는 무엇입니까? 가설: " + hypothesis,
            ["함의", "중립", "모순"],
            label,
            "premise:" + get_text_id(premise),
        )
        row["id"] = "klue_nli:" + get_text(item, "guid")
        row["text_source"] = item.get("source")
        rows.append(row)
    validate_records(rows)
    return rows


# Menyusun pilihan negasi Thunder dan menyeimbangkan posisi jawaban benar agar posisi
# pilihan tidak menjadi petunjuk.
def make_thunder_rows(items, source, split, seed=42):
    rows = []
    for number, item in enumerate(items):
        if item.get("raw_id") is None:
            raise ValueError("Thunder raw_id is required for source grouping.")
        wrong = [
            get_text(item, "local_negation"),
            get_text(item, "contradiction"),
            get_text(item, "paraphrase"),
        ]
        text_id = str(item.get("idx", number))
        random.Random(f"{seed}:{split}:{text_id}").shuffle(wrong)
        # Balance the correct position; never always put the answer first.
        target = number % 4
        options = list(wrong)
        options.insert(target, get_text(item, "standard_negation"))
        row = make_row(
            source,
            split,
            number,
            get_text(item, "original_sentence"),
            "주어진 문장의 올바른 부정문을 고르세요.",
            options,
            target,
            "thunder_source:" + str(item["raw_id"]),
        )
        row["source_id"] = text_id
        rows.append(row)
    validate_records(rows)
    return rows


# Mengubah contoh SentiNeg menjadi pilihan sentimen negatif atau positif tanpa
# menganggap labelnya sebagai label kebenaran.
def make_sentineg_rows(items, source, split):
    rows = []
    for number, item in enumerate(items):
        label = item["label"]
        if type(label) is not int or label not in (0, 1):
            raise ValueError("SentiNeg label must be integer 0 or 1.")
        sentence = get_text(item, "sentence")
        row = make_row(
            source,
            split,
            number,
            sentence,
            "이 문장에 나타난 감정은 무엇입니까?",
            ["부정적인 감정", "긍정적인 감정"],
            label,
            "sentence:" + get_text_id(sentence),
        )
        rows.append(row)
    validate_records(rows)
    return rows


# Memilih fungsi konversi yang cocok dengan dataset agar tiap sumber memakai aturan
# label yang benar.
def make_rows(name, items, source, split, seed=42):
    if name == "klue":
        return make_klue_rows(items, source, split)
    if name == "thunder":
        return make_thunder_rows(items, source, split, seed)
    if name == "sentineg":
        return make_sentineg_rows(items, source, split)
    raise ValueError("Unknown dataset name.")


# Membagi data training berdasarkan grup menjadi bagian fitting, selection, dan
# calibration tanpa memecah grup yang sama.
def split_train(rows, *, need_selection, seed=42):
    groups = sorted({row["group_id"] for row in rows})
    if len(groups) < 3:
        raise ValueError("At least three training groups are required.")
    random.Random(seed).shuffle(groups)
    size = max(1, len(groups) // 10)
    choices = {}
    for number, group in enumerate(groups):
        if number < size:
            choices[group] = "calibration"
        elif need_selection and number < 2 * size:
            choices[group] = "selection"
        else:
            choices[group] = "train"
    parts = {"train": [], "calibration": []}
    if need_selection:
        parts["selection"] = []
    for row in rows:
        split = choices[row["group_id"]]
        parts[split].append(dict(row, split=split))
    return parts


# Menyiapkan seluruh split sesuai protokol dataset dan mencatat baris yang dipakai
# maupun yang sengaja tidak dipakai.
def make_data(name, data, source, *, seed=42):
    sentineg_mode = "origin_clean"
    rows = {}
    for split, items in data.items():
        rows[split] = make_rows(name, items, source, split, seed)
    unused = []
    references = []
    origin_count = 0
    if name == "sentineg":
        references = rows["test_originated"]
        origin_texts = {get_text_id(row["state"]) for row in references}
        for split in ("train", "validation"):
            kept = []
            for row in rows[split]:
                is_origin = get_text_id(row["state"]) in origin_texts
                if is_origin:
                    origin_count += 1
                if is_origin:
                    unused.append(
                        dict(row, reason="Origin of an official SentiNeg test item.")
                    )
                else:
                    kept.append(row)
            rows[split] = kept
    parts = split_train(rows["train"], need_selection=name == "klue", seed=seed)
    if name == "klue":
        # Public KLUE development labels are held out as test, not used to tune.
        parts["test"] = [dict(row, split="test") for row in rows["validation"]]
    else:
        parts["selection"] = [
            dict(row, split="selection") for row in rows["validation"]
        ]
        parts["test"] = [dict(row, split="test") for row in rows["test"]]
    split_info = manifest(parts)
    expected = sum(
        len(items) for key, items in data.items() if key != "test_originated"
    )
    used = sum(len(items) for items in parts.values())
    if used + len(unused) != expected:
        raise RuntimeError("Some source rows were lost during conversion.")
    info = dict(
        seed=seed,
        source=source,
        source_counts={
            split_name: len(split_rows) for split_name, split_rows in data.items()
        },
        counts={
            split_name: len(split_rows) for split_name, split_rows in parts.items()
        },
        split_info=split_info,
        unused_count=len(unused),
        reference_count=len(references),
        all_primary_rows_accounted_for=used + len(unused) == expected,
        protocol=(
            "KLUE public-development-as-test"
            if name == "klue"
            else "Official validation/test boundaries"
        ),
        training_split=(
            "Grouped 80/10/10"
            if name == "klue"
            else "Grouped train/calibration 90/10; official validation for selection"
        ),
        sentineg_mode=sentineg_mode if name == "sentineg" else None,
        source_origin_overlap=origin_count,
        pair_labels_created=False,
        limits="Exact/group checks do not establish absence of semantic duplicates or pretraining contamination.",
    )
    return parts, unused, references, info


# Menyimpan split dan catatan data beserta sidik jarinya agar hasil persiapan dapat
# diperiksa kembali.
def save_data(folder, parts, unused, references, info):
    folder = Path(folder)
    if (folder / "data_info.json").exists() or any(
        (folder / f"{name}.jsonl").exists() for name in parts
    ):
        raise FileExistsError("Prepared files exist. Use a new output directory.")
    folder.mkdir(parents=True, exist_ok=True)
    files = dict(parts)
    files["unused"] = unused
    files["origin_reference"] = references
    for name, rows in files.items():
        with (folder / f"{name}.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    info["output_files"] = {}
    for name in files:
        path = folder / f"{name}.jsonl"
        info["output_files"][name] = dict(
            rows=len(files[name]), sha256=get_file_id(path)
        )
    (folder / "data_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


# Memeriksa kecocokan pengaturan dan sidik jari hasil lama sebelum data yang sudah
# disiapkan dipakai ulang.
def check_saved_data(folder, source, seed, sentineg_mode=None):
    folder = Path(folder)
    info = json.loads((folder / "data_info.json").read_text(encoding="utf-8"))
    if (
        info["source"] != source
        or info["seed"] != seed
        or info["sentineg_mode"] != sentineg_mode
    ):
        raise ValueError(
            "Saved data use another revision, seed or protocol. Choose a new output directory."
        )
    for name, file_info in info["output_files"].items():
        if get_file_id(folder / f"{name}.jsonl") != file_info["sha256"]:
            raise ValueError(
                "Saved data changed. Do not reuse them as the original prepared release."
            )
    return info
