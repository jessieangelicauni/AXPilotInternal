from dataclasses import replace
import copy
import pytest
import torch
from korean_decision.qwen import QwenBackbone, QwenDecisionModel, config_from_qwen
from transformers import Qwen3Model


# Membuat Qwen kecil dengan adapter yang sama seperti jalur utama.
def make_model(config):
    return QwenDecisionModel(
        QwenBackbone(Qwen3Model(config), config_from_qwen(config, max_length=256)),
        lora_rank=2,
        lora_alpha=4,
    )


from korean_decision.training import TrainConfig, Trainer, load_checkpoint
from korean_decision.records import manifest, reject_overlap


# Membuat baris data kecil dengan ID dan grup yang terpisah untuk menguji training serta
# kebocoran data.
def rows(split, count):
    return [
        dict(
            id=f"{split}:{index}",
            group_id=f"{split}:group{index}",
            source="unit",
            split=split,
            state=f"{split} statement {index}",
            question="which?",
            options=["no", "yes"],
            target=index % 2,
        )
        for index in range(count)
    ]


# Membuat fungsi penyusun batch buatan yang memakai ukuran vocabulary model pengujian.
def collate(config):
    # Mengubah baris contoh tes menjadi tensor token yang tetap agar hasil training
    # dapat dibandingkan.
    def make(records):
        ids = torch.tensor(
            [
                [
                    1
                    + (sum(map(ord, row["state"])) + token_index)
                    % (config.vocab_size - 1)
                    for token_index in range(5)
                ]
                for row in records
            ]
        )
        return dict(
            input_ids=ids,
            attention_mask=torch.ones_like(ids, dtype=torch.bool),
            segment_ids=torch.ones_like(ids),
            candidate_mask=torch.ones(len(records), 2, dtype=torch.bool),
            label_ids=torch.tensor([4, 5]),
        )

    return make


# Membuat pengaturan training CPU yang singkat agar pengujian selesai dengan sumber daya
# kecil.
def configuration(**kwargs):
    return TrainConfig(
        device="cpu",
        amp="none",
        epochs=2,
        batch_size=2,
        accumulation=2,
        learning_rate=1e-3,
        checkpoint_every=1,
        **kwargs,
    )


# Memastikan training yang dilanjutkan menghasilkan bobot dan optimizer persis sama,
# termasuk saat dropout aktif.
def test_resume_exact_with_dropout_optimizer_and_rng(config, tmp_path):
    config.attention_dropout = 0.2
    model = make_model(config)
    initial = copy.deepcopy(model.state_dict())
    train, selection = rows("train", 7), rows("selection", 4)
    first = Trainer(
        model,
        collate(config),
        train,
        selection,
        configuration(),
        tmp_path / "continuous",
    )
    assert first.fit()["status"] == "completed"
    interrupted_model = make_model(config)
    interrupted_model.load_state_dict(initial)
    second = Trainer(
        interrupted_model,
        collate(config),
        train,
        selection,
        configuration(),
        tmp_path / "resumed",
    )
    assert second.fit(stop_after_steps=1)["status"] == "partial"
    restored = Trainer(
        make_model(config),
        collate(config),
        train,
        selection,
        configuration(),
        tmp_path / "resumed",
    )
    assert restored.fit(resume=tmp_path / "resumed/partial.pt")["status"] == "completed"
    for key, value in first.model.state_dict().items():
        torch.testing.assert_close(
            value, restored.model.state_dict()[key], atol=0, rtol=0
        )
    assert first.state == restored.state
    one = load_checkpoint(tmp_path / "continuous/last.pt")
    two = load_checkpoint(tmp_path / "resumed/last.pt")
    for index, item in one["optimizer"]["state"].items():
        for key, value in item.items():
            torch.testing.assert_close(
                value, two["optimizer"]["state"][index][key], atol=0, rtol=0
            )
    assert (tmp_path / "resumed/best.pt").exists()
    assert not list((tmp_path / "resumed").glob("*.tmp"))


# Memastikan batch akumulasi terakhir yang lebih pendek tetap memakai pembobotan loss
# yang benar.
def test_short_accumulation_window_matches_large_batch(config, tmp_path):
    config.attention_dropout = 0.0
    initial = make_model(config).state_dict()
    results = []
    for name, batch, accumulation in [("large", 4, 1), ("micro", 1, 4)]:
        model = make_model(config)
        model.load_state_dict(initial)
        train_config = replace(
            configuration(), epochs=1, batch_size=batch, accumulation=accumulation
        )
        trainer = Trainer(
            model,
            collate(config),
            rows("train", 7),
            rows("selection", 4),
            train_config,
            tmp_path / name,
        )
        # SGD isolates normalization. Adam can amplify near-zero attention-bias
        # roundoff differently for microbatch vs batched matrix kernels.
        trainer.optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        trainer.fit()
        results.append(model.state_dict())
    for key in results[0]:
        torch.testing.assert_close(
            results[0][key], results[1][key], atol=2e-6, rtol=2e-5
        )


# Memastikan early stopping bekerja dan resume menolak data atau folder eksperimen yang
# tidak sesuai.
def test_early_stopping_and_resume_guard(config, tmp_path, monkeypatch):
    # Menghasilkan prediksi tetap agar tes bisa memicu early stopping tanpa bergantung
    # pada kemajuan model.
    def constant(model, records, make_batch, **kwargs):
        return [
            dict(logits=[0.0, 0.0], target=row["target"], prediction=0)
            for row in records
        ]

    monkeypatch.setattr("korean_decision.training.predict", constant)
    train_config = replace(configuration(), epochs=8, patience=1)
    trainer = Trainer(
        make_model(config),
        collate(config),
        rows("train", 4),
        rows("selection", 4),
        train_config,
        tmp_path,
    )
    trainer.fit()
    assert trainer.state["epoch"] == 2
    assert trainer.state["completed"]
    other = Trainer(
        make_model(config),
        collate(config),
        rows("train", 5),
        rows("selection", 4),
        train_config,
        tmp_path,
    )
    with pytest.raises(ValueError, match="mismatch"):
        other.fit(resume=tmp_path / "last.pt")
    with pytest.raises(FileExistsError):
        trainer.fit()


# Memastikan encoder beku tidak berubah dan checkpoint partial menyimpan posisi training
# yang benar.
def test_frozen_encoder_and_partial_checkpoint(config, tmp_path):
    model = make_model(config)
    before = {
        key: value.detach().clone()
        for key, value in model.encoder.named_parameters()
        if not value.requires_grad
    }
    trainer = Trainer(
        model,
        collate(config),
        rows("train", 4),
        rows("selection", 4),
        configuration(),
        tmp_path,
    )
    trainer.fit(stop_after_steps=1)
    for key, value in before.items():
        torch.testing.assert_close(
            value, dict(model.encoder.named_parameters())[key], atol=0, rtol=0
        )
    assert all(
        parameter.grad is None
        for parameter in model.encoder.parameters()
        if not parameter.requires_grad
    )
    assert load_checkpoint(tmp_path / "partial.pt")["state"]["cursor"] == 4


# Memastikan pengaturan training yang salah ditolak sebelum eksperimen dimulai.
@pytest.mark.parametrize(
    "changes",
    [
        dict(batch_size=0),
        dict(learning_rate=float("nan")),
        dict(accumulation=True),
        dict(device="cpu", amp="fp16"),
        dict(seed=-1),
    ],
)
def test_invalid_training_settings(changes):
    values = dict(device="cpu", amp="none")
    values.update(changes)
    with pytest.raises(ValueError):
        TrainConfig(**values)


# Memastikan contoh dengan grup atau isi yang bocor antar-split terdeteksi.
def test_split_leakage_checks():
    train, selection = rows("train", 4), rows("selection", 4)
    previous = manifest({"train": train, "selection": selection})
    test = rows("test", 4)
    reject_overlap(test, previous)
    test[0]["group_id"] = train[0]["group_id"]
    with pytest.raises(ValueError, match="leakage"):
        reject_overlap(test, previous)
    selection[0]["state"] = train[0]["state"]
    with pytest.raises(ValueError, match="texts"):
        manifest({"train": train, "selection": selection})
    train[0]["human_verified"] = False
    with pytest.raises(ValueError, match="unreviewed"):
        manifest({"train": train})


# Memastikan interupsi saat optimizer berubah tidak menimpa checkpoint terakhir yang
# masih aman.
def test_interrupted_optimizer_never_overwrites_last_safe_state(
    config, tmp_path, monkeypatch
):
    model = make_model(config)
    before = copy.deepcopy(model.state_dict())
    trainer = Trainer(
        model,
        collate(config),
        rows("train", 4),
        rows("selection", 4),
        configuration(),
        tmp_path,
    )
    original_step = trainer.optimizer.step

    # Menirukan interupsi setelah update optimizer agar keamanan checkpoint saat proses
    # terhenti dapat diperiksa.
    def interrupted(*arguments, **kwargs):
        original_step(*arguments, **kwargs)
        raise KeyboardInterrupt("simulated interruption after optimizer mutation")

    monkeypatch.setattr(trainer.optimizer, "step", interrupted)
    with pytest.raises(KeyboardInterrupt):
        trainer.fit()
    saved = load_checkpoint(tmp_path / "last.pt")
    assert saved["state"]["global_step"] == 0
    for key, value in before.items():
        torch.testing.assert_close(value, saved["model"][key], atol=0, rtol=0)


# Menolak checkpoint desain sebelumnya agar kontrol eksperimen yang berbeda tidak tercampur.
def test_previous_checkpoint_format_is_rejected(tmp_path):
    path = tmp_path / "previous.pt"
    torch.save(dict(format_version=2), path)
    with pytest.raises(ValueError, match="unsupported checkpoint"):
        load_checkpoint(path)
