import copy
import json
import os
from pathlib import Path
import pytest
from korean_decision.data import (
    load_sources,
    load_data,
    make_klue_rows,
    make_thunder_rows,
    make_sentineg_rows,
    make_data,
    save_data,
    check_saved_data,
)
from korean_decision.records import manifest


# Mengambil pengaturan sumber dataset yang dipin untuk dipakai dalam tes adapter.
def source(name):
    return load_sources()[name]


# Membuat contoh sentimen kecil agar aturan pemisahan SentiNeg dapat diuji tanpa
# mengunduh data.
def sentiment_rows(prefix, count):
    rows = []
    for number in range(count):
        rows.append({"sentence": f"{prefix} 문장 {number}", "label": number % 2})
    return rows


# Memastikan mapping label KLUE benar dan premis yang sama mendapat grup yang sama.
def test_klue_label_mapping_and_group_names():
    items = []
    for number in range(3):
        items.append(
            dict(
                guid=str(number),
                premise="같은 전제",
                hypothesis=f"가설 {number}",
                label=number,
            )
        )
    rows = make_klue_rows(items, source("klue"), "train")
    assert [row["target"] for row in rows] == [0, 1, 2]
    assert rows[0]["options"] == ["함의", "중립", "모순"]
    assert len({row["group_id"] for row in rows}) == 1
    with pytest.raises(ValueError):
        make_klue_rows([dict(items[0], label=True)], source("klue"), "train")
    with pytest.raises(ValueError):
        make_klue_rows([dict(items[0], hypothesis="")], source("klue"), "train")


# Memastikan jawaban Thunder memakai teks negasi yang benar dan posisi jawabannya
# bergantian.
def test_thunder_uses_correct_text_with_balanced_options():
    items = []
    for number in range(12):
        items.append(
            dict(
                idx=str(number),
                raw_id=number,
                original_sentence=f"원문 {number}",
                standard_negation=f"정답 {number}",
                local_negation=f"부분 부정 {number}",
                contradiction=f"모순 {number}",
                paraphrase=f"바꿔쓰기 {number}",
            )
        )
    rows = make_thunder_rows(items, source("thunder"), "train")
    assert rows == make_thunder_rows(items, source("thunder"), "train")
    assert [row["target"] for row in rows] == [0, 1, 2, 3] * 3
    for item, row in zip(items, rows):
        assert row["options"][row["target"]] == item["standard_negation"]
        assert len(row["options"]) == 4
        assert "pair_id" not in row  # No invented contrast-pair annotation.
    with pytest.raises(ValueError):
        make_thunder_rows([dict(items[0], raw_id=None)], source("thunder"), "train")


# Memastikan protokol origin-clean menjaga semua baris test dan mencatat data training
# yang dikeluarkan.
def test_origin_clean_keeps_all_official_test_rows_and_records_exclusions(tmp_path):
    data = dict(
        train=sentiment_rows("학습", 30),
        validation=sentiment_rows("선택", 4),
        test=sentiment_rows("시험", 4),
        test_originated=sentiment_rows("학습", 4),
    )
    parts, unused, refs, info = make_data("sentineg", data, source("sentineg"))
    assert len(unused) == 4
    assert info["source_origin_overlap"] == 4
    assert len(parts["test"]) == 4
    assert info["all_primary_rows_accounted_for"]
    assert sum(map(len, parts.values())) + len(unused) == 38
    assert len(refs) == 4
    save_data(tmp_path, parts, unused, refs, info)
    assert (
        len((tmp_path / "unused.jsonl").read_text(encoding="utf-8").splitlines()) == 4
    )
    saved = json.loads((tmp_path / "data_info.json").read_text(encoding="utf-8"))
    assert saved["output_files"]["test"]["rows"] == 4
    assert (
        check_saved_data(tmp_path, source("sentineg"), 42, "origin_clean")["counts"]
        == info["counts"]
    )
    with pytest.raises(ValueError):
        check_saved_data(tmp_path, source("sentineg"), 43, "origin_clean")
    with pytest.raises(FileExistsError):
        save_data(tmp_path, parts, unused, refs, info)
    with (tmp_path / "test.jsonl").open("a", encoding="utf-8") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="changed"):
        check_saved_data(tmp_path, source("sentineg"), 42, "origin_clean")


# Memastikan sumber Thunder yang bertumpang tindih antar-split terdeteksi, bukan
# diabaikan.
def test_thunder_source_overlap_is_not_silently_ignored():
    source_row = dict(
        idx="1",
        raw_id=7,
        original_sentence="원문",
        standard_negation="부정",
        local_negation="일부",
        contradiction="모순",
        paraphrase="같은 뜻",
    )
    train = []
    for number in range(12):
        train.append(
            dict(
                source_row,
                idx=str(number),
                raw_id=number,
                original_sentence=str(number),
            )
        )
    data = dict(
        train=train,
        validation=[dict(source_row, idx="val", raw_id=1)],
        test=[dict(source_row, idx="test", raw_id=99)],
    )
    with pytest.raises(ValueError, match="leakage"):
        make_data("thunder", data, source("thunder"))


# Memastikan data yang memerlukan izin menghasilkan pesan jelas dan tidak diganti dengan
# data buatan.
def test_access_error_is_clear(monkeypatch):
    import httpx
    from huggingface_hub.errors import GatedRepoError

    # Menirukan penolakan akses dataset agar pesan kegagalan dapat diuji tanpa
    # permintaan jaringan.
    def denied(*arguments, **kwargs):
        response = httpx.Response(
            401, request=httpx.Request("GET", "https://huggingface.co/")
        )
        raise GatedRepoError("access required", response=response)

    monkeypatch.setattr("korean_decision.data.hf_hub_download", denied)
    with pytest.raises(PermissionError, match="No data were substituted"):
        load_data(source("thunder"))


# Memeriksa konversi dataset asli yang sudah ada di cache serta kecocokan jumlah baris
# dan sidik jarinya.
@pytest.mark.skipif(
    os.environ.get("RUN_DATA_TESTS") != "1", reason="cached real data opt-in required"
)
@pytest.mark.parametrize("name", ["klue", "sentineg"])
def test_cached_real_data_conversion(name):
    raw, files = load_data(
        source(name),
        cache=os.environ.get("DATA_TEST_CACHE", "artifacts/data_cache"),
        offline=True,
    )
    parts, unused, refs, info = make_data(name, raw, source(name))
    assert info["all_primary_rows_accounted_for"]
    assert set(parts) == {"train", "selection", "calibration", "test"}
    assert all(files[split]["sha256"] for split in raw)
    manifest(parts)
    if name == "klue":
        assert sum(map(len, parts.values())) == 27998
        assert len(parts["test"]) == 3000
    else:
        assert len(parts["test"]) == 397
        assert len(unused) == 396
