"""Generate the unexecuted Qwen GPU notebook with relative paths."""

import json
from pathlib import Path


# Membuat sel penjelasan agar langkah eksperimen mudah diikuti.
def markdown(text):
    return dict(
        cell_type="markdown", metadata={}, source=text.splitlines(keepends=True)
    )


# Membuat sel kode kosong hasil eksekusi agar notebook tidak mengklaim sudah dijalankan.
def code(text):
    return dict(
        cell_type="code",
        metadata={},
        execution_count=None,
        outputs=[],
        source=text.splitlines(keepends=True),
    )


cells = [
    markdown(
        """# Keputusan satu forward pass dengan Qwen3-0.6B
Notebook ini memakai PyTorch dan adapter LoRA. Model membaca passage, pertanyaan,
dan pilihan dalam satu prompt, lalu mengambil skor token A/B/C. Tidak ada loop
generate(). Notebook belum dijalankan pada GPU. Model kecil acak untuk tes tidak
menjadi bukti akurasi bahasa Korea. Lihat docs/QWEN.md.
"""
    ),
    code(
        """from pathlib import Path
import json
import os
import subprocess
import sys
import torch

if not Path("configs/rtx5050_qwen.json").is_file():
    if Path("../configs/rtx5050_qwen.json").is_file():
        os.chdir("..")
assert Path("configs/rtx5050_qwen.json").is_file(), "Mulai dari folder proyek."
assert torch.cuda.is_available(), "PyTorch CUDA belum tersedia."
print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
"""
    ),
    markdown(
        """## Pilih dataset dan pengaturan
Pilih klue, sentineg, atau thunder. Thunder membutuhkan izin akses resmi.
Persiapan tidak mengganti data yang gagal diunduh dengan data buatan.
Audit memakai panjang prompt Qwen lengkap, termasuk instruksi dan semua pilihan.
Config Qwen diambil dari folder configs agar file data lama tidak memilih
backbone lama secara tidak sengaja. Pilihan precision disimpan secara eksplisit.
"""
    ),
    code(
        """data_name = "sentineg"
data_folders = {
    "klue": "klue_nli",
    "sentineg": "kobest_sentineg",
    "thunder": "thunder_konubench",
}
subprocess.run(
    [sys.executable, "scripts/prepare_data.py", "--dataset", data_name],
    check=True,
)
data_folder = Path("data") / data_folders[data_name]
subprocess.run(
    [sys.executable, "scripts/check_data_lengths.py",
     "--data-dir", str(data_folder)],
    check=True,
)
settings = json.loads(Path("configs/rtx5050_qwen.json").read_text(encoding="utf-8"))
if torch.cuda.is_bf16_supported():
    settings["training"]["amp"] = "bf16"
    settings["model"]["load_dtype"] = "bfloat16"
else:
    settings["training"]["amp"] = "fp16"
    settings["model"]["load_dtype"] = "float16"
config_file = Path("artifacts") / f"{data_name}_qwen_gpu_config.json"
config_file.parent.mkdir(parents=True, exist_ok=True)
config_file.write_text(json.dumps(settings, indent=2), encoding="utf-8")
print(settings)
"""
    ),
    code(
        """# Menjalankan satu varian Qwen dengan seed dan folder terpisah agar hasil tidak tertimpa.
def train_one(variant="future", seed=42, head_rank=8, resume=None):
    run_folder = (
        Path("runs") / "qwen3" / data_name
        / f"{variant}_r{head_rank}_seed{seed}"
    )
    command = [
        sys.executable, "scripts/train_decision.py",
        "--config", str(config_file),
        "--train", str(data_folder / "train.jsonl"),
        "--selection", str(data_folder / "selection.jsonl"),
        "--variant", variant, "--head-rank", str(head_rank),
        "--seed", str(seed), "--run-dir", str(run_folder),
    ]
    if resume is not None:
        command += ["--resume", str(resume)]
    subprocess.run(command, check=True)
    return run_folder

"""
    ),
    markdown(
        """## Memori, resume, dan pembanding
Ukur memori terlebih dahulu dengan scripts/profile_qwen.py di GPU tujuan.
Future membaca ringkasan token berikutnya dalam setiap bagian teks.
Past memakai anggaran dan bobot awal yang sama, dengan arah konteks berbeda.
Local, adapter biasa, dan kontrol operator LoReFT menguji penjelasan alternatif.
Semua head mulai dari identity dan tidak menambah LayerNorm. Semua memakai prompt,
backbone, adapter LoRA, dan readout yang sama. Angka yang lebih baik belum terbukti.
Checkpoint backbone pretrained yang dipin menyimpan adapter dan modul tambahan,
bukan salinan penuh bobot dasar. Jangan membuka kembali bobot dasar saat memakai LoRA.
"""
    ),
    code(
        """# Mengukur memori sebelum menjalankan matriks studi inti.
for variant in ["baseline", "adapter", "local", "past", "future", "loreft"]:
    subprocess.run([
        sys.executable, "scripts/profile_qwen.py", "--config", str(config_file),
        "--variant", variant, "--lengths", "128", "256", "512",
        "--warmup", "5", "--repeats", "20",
        "--run-dir", str(Path("artifacts") / f"{data_name}_{variant}_gpu_probe"),
    ], check=True)

# Menjalankan kontrol utama dan ablasi dengan lima seed yang cocok.
run_folders = []
for seed in [42, 43, 44, 45, 46]:
    for variant in ["baseline", "adapter", "local", "past", "future", "loreft"]:
        run_folders.append(train_one(variant=variant, seed=seed))

"""
    ),
    markdown(
        """## Kalibrasi dahulu, lalu test
Checkpoint terbaik dipilih dari selection saja. Temperature
dipasang dari calibration saja. Jalankan test setelah pilihan eksperimen dibekukan.
Tidak ada jaminan bahwa mengubah urutan pilihan tidak mengubah prediksi Qwen;
sensitivitas urutan pilihan perlu diukur sebagai eksperimen tersendiri.
"""
    ),
    code(
        """# Memasang temperature setiap checkpoint pada split calibration yang terpisah.
for run_folder in run_folders:
    subprocess.run([
        sys.executable, "scripts/evaluate_decision.py",
        "--checkpoint", str(run_folder / "best.pt"),
        "--data", str(data_folder / "calibration.jsonl"),
        "--split", "calibration", "--output", str(run_folder / "calibration.json"),
    ], check=True)
"""
    ),
    code(
        """# Menguji checkpoint dengan temperature yang dibekukan setelah protokol selesai dipilih.
for run_folder in run_folders:
    subprocess.run([
        sys.executable, "scripts/evaluate_decision.py",
        "--checkpoint", str(run_folder / "best.pt"),
        "--data", str(data_folder / "test.jsonl"), "--split", "test",
        "--check-answer-order",
        "--calibration-artifact", str(run_folder / "calibration.json"),
        "--output", str(run_folder / "test.json"),
    ], check=True)
"""
    ),
    markdown(
        """## Simpan laporan
Simpan experiment.json, history.json, run_report.json, checkpoint, dan prediksi.
Bandingkan beberapa seed memakai scripts/compare_runs.py.
Endpoint utama adalah selisih akurasi pada seed dan grup yang sama.
Uji primer adalah future versus past pada SentiNeg. Analisis lain secondary/exploratory.
Head rank 4/8/16 hanya diperiksa melalui selection; test tidak memilih rank.
"""
    ),
]
root = Path(__file__).resolve().parents[1]
for index, cell in enumerate(cells):
    cell["id"] = f"qwen-cell-{index:02d}"
target = root / "notebooks/RTX5050_Research.ipynb"
target.parent.mkdir(parents=True, exist_ok=True)
notebook = dict(
    cells=cells,
    metadata=dict(
        kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        language_info=dict(name="python", version="3.11"),
    ),
    nbformat=4,
    nbformat_minor=5,
)
target.write_text(
    json.dumps(notebook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
print("Wrote unexecuted Qwen notebook.")
