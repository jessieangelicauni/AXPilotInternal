"""Training, resume, scrambling and paired comparison on tiny random models."""

import copy
import json
from pathlib import Path
import numpy
import pytest
import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.convert_slow_tokenizer import bytes_to_unicode
from korean_decision.study import StudyModel, compare, load_run, predict, scramble_words, split_rows, train_run

CONFIG = json.loads(Path("configs/study.json").read_text(encoding="utf-8"))
SYMBOLS = bytes_to_unicode()


class ByteTokenizer:
    """Byte tokenizer with one merged token, enough to exercise re-splitting offline."""

    is_fast, all_special_ids, pad_token_id, eos_token_id = True, [257], 257, 257

    # Menambahkan satu token gabungan agar ada kata yang dapat dipecah ulang.
    def __init__(self):
        self.pieces = [bytes([n]) for n in range(256)] + ["가다".encode()] + [b"<pad>"]
        self.pieces += ["가".encode(), "다".encode()]

    # Mengembalikan simbol byte dengan format tokenizer Qwen.
    def convert_ids_to_tokens(self, index):
        return "".join(SYMBOLS[b] for b in self.pieces[index])

    # Mengembalikan kosakata simbol ke ID.
    def get_vocab(self):
        return {self.convert_ids_to_tokens(n): n for n in range(len(self.pieces))}

    # Mengodekan huruf pilihan sebagai satu token.
    def encode(self, text, add_special_tokens=False):
        return self(text)["input_ids"]

    # Membaca teks secara rakus: token gabungan dahulu, lalu byte.
    def __call__(self, text, **_):
        ids, offsets, position = [], [], 0
        while position < len(text):
            if text.startswith("가다", position):
                ids.append(256)
                offsets.append((position, position + 2))
                position += 2
                continue
            for value in text[position].encode():
                ids.append(value)
                offsets.append((position, position + 1))
            position += 1
        return {"input_ids": ids, "offset_mapping": offsets}


# Menyusun model kecil dengan satu layer recurrent dan satu attention.
def build(arm):
    torch.manual_seed(0)
    config = Qwen3_5TextConfig(
        vocab_size=260, hidden_size=32, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
        tie_word_embeddings=True)
    return StudyModel(Qwen3_5ForCausalLM(config), ByteTokenizer(), CONFIG["arms"][arm], CONFIG)


ITEMS = [("copa", n, (f"가다 {n}", "가다?", ["가", "나"], n % 2)) for n in range(24)]


# Padding, bobot beku, dan jumlah parameter terlatih harus benar pada setiap arm.
@pytest.mark.parametrize("arm", ["control", "augment", "word_memory", "scrambled"])
def test_arms(arm):
    model = build(arm)
    together = model(ITEMS[8:11], limit=256)
    alone = torch.cat([model([item], limit=256) for item in ITEMS[8:11]])
    assert torch.allclose(together, alone, atol=1e-5)
    names = set(model.trained())
    assert any("word_scale" in n for n in names) == (arm in ("word_memory", "scrambled"))
    assert all("word_scale" in n or "adapter_" in n for n in names)


# Re-split menambah token tanpa mengubah tata letak kata yang dibaca memori.
def test_resplit_changes_tokens_only():
    model = build("word_memory")
    model.config = dict(CONFIG, resplit_rate=1)
    ids, mask, words, units = model.batch(ITEMS[:1], limit=256)
    more, more_mask, more_words, more_units = model.batch(ITEMS[:1], limit=256, split_seed=3)
    assert more_mask.sum() > mask.sum()
    layout = lambda w, u: dict(zip(w[0].tolist(), u[0].tolist()))
    assert layout(words, units) == layout(more_words, more_units)


# Run yang terputus harus menghasilkan bobot yang sama persis dengan run utuh.
def test_resume_is_exact(tmp_path):
    config = dict(CONFIG, batch_size=4, checkpoint_every=2, epochs=1)
    full = build("word_memory")
    train_run(full, ITEMS, seed=5, learning_rate=1e-3, folder=tmp_path / "full", config=config)
    part = build("word_memory")
    original, calls = part.forward, []

    # Memutus training setelah checkpoint pertama.
    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    part.forward = failing
    with pytest.raises(KeyboardInterrupt):
        train_run(part, ITEMS, seed=5, learning_rate=1e-3, folder=tmp_path / "part", config=config)
    assert (tmp_path / "part" / "partial.pt").exists()
    again = build("word_memory")
    result = train_run(again, ITEMS, seed=5, learning_rate=1e-3, folder=tmp_path / "part", config=config)
    assert result["steps"] == 6
    for name, value in full.trained().items():
        assert torch.equal(value, again.trained()[name]), name
    before = build("word_memory").trained()
    assert any(not torch.equal(v, before[n]) for n, v in full.trained().items() if "word_scale" in n)
    fresh = build("word_memory")
    load_run(fresh, tmp_path / "part")
    assert predict(fresh, ITEMS[:3], limit=256, batch_size=2) == predict(full, ITEMS[:3], limit=256, batch_size=2)
    with pytest.raises(ValueError, match="different arm"):
        load_run(build("control"), tmp_path / "part")
    with pytest.raises(ValueError, match="different run"):
        torch.save(dict(identity={}), tmp_path / "full" / "partial.pt")
        train_run(build("word_memory"), ITEMS, seed=5, learning_rate=1e-3, folder=tmp_path / "full", config=config)


# Batas kata acak mempertahankan jumlah token dan ukuran kata, tetapi mengubah posisinya.
def test_scramble():
    words, units = [0, 0, 1, 2, 2, 2], [4, 4, 1, 6, 6, 6]
    seen = {tuple(scramble_words(words, units, n)[0]) for n in range(9)}
    assert len(seen) > 1
    new_words, new_units = scramble_words(words, units, 1)
    assert sorted(new_units) == sorted(units) and new_words == sorted(new_words)


# Sumber teks yang sama tidak boleh berada di dua bagian data.
def test_groups_do_not_cross_parts():
    rows = [dict(word=f"w{n // 3}", context_1=f"[a]{n}", context_2="b", label=n % 2) for n in range(90)]
    config = dict(CONFIG, train_items=30, selection_items=9, calibration_items=9)
    parts = split_rows("wic", rows, [ByteTokenizer()], config)
    groups = [{index // 3 for _, index, _ in part} for part in parts.values()]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    with pytest.raises(ValueError, match="not enough"):
        split_rows("wic", rows, [ByteTokenizer()], dict(config, train_items=900))


# Selisih berpasangan nol harus nol; selisih tetap harus memberi interval yang tidak memuat nol.
def test_compare():
    values = {"a": numpy.random.default_rng(0).random((3, 50)), "b": numpy.random.default_rng(1).random((3, 20))}
    assert compare(values, copy.deepcopy(values), 50)["interval95"] == [0.0, 0.0]
    lower = compare({k: v - 0.1 for k, v in values.items()}, values, 50)
    assert lower["interval95"][1] < 0 and lower["difference"] == pytest.approx(-0.1)
