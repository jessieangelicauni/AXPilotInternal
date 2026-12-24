# Melanjutkan di laptop lain

**Status: uji negasi ganda sudah dihentikan, jadi `composition_dev2` tidak perlu dijalankan lagi.** Tunggu arah baru.

## 1. Ambil branch

    git clone https://github.com/jessieangelicauni/AXPilotInternal.git
    cd AXPilotInternal
    git checkout claude/project-thread-lcrq58

Bila repo sudah ada: `git fetch origin`, `git checkout claude/project-thread-lcrq58`, lalu `git pull`.

## 2. Siapkan Python

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1

Perintah kedua untuk Windows PowerShell; di Linux gunakan `source .venv/bin/activate`. Pasang PyTorch CUDA dari
[selector resmi](https://pytorch.org/get-started/locally/) lebih dahulu, lalu:

    python -m pip install -e ".[data,test]"
    python -c "import torch; print(torch.cuda.is_available())"
    python -m pytest -q

Baris kedua harus mencetak `True` untuk memakai GPU.

Di Ubuntu (termasuk WSL), pasang compiler C lebih dahulu: `sudo apt install build-essential`. Tanpa itu `torch.compile`
berhenti dengan "Failed to find C compiler". Bila unduhan Hugging Face sangat lambat, jalankan `export HF_HUB_DISABLE_XET=1`.

## 3. Jalankan uji negasi

    export PYTHONPATH=src
    python scripts/run_composition_test.py --config configs/composition_dev2.json --run-dir runs/composition_dev2 --device cuda

Bobot (sekitar 6 GB) diunduh otomatis. Bila terputus, jalankan perintah yang sama; head yang sudah selesai dilewati.
Kecepatan dan memori tercatat di `runs/composition_dev2/*_speed.json`. Uji akhir belum boleh dijalankan sebelum
aturannya di-commit, karena 300 kata kerja test hanya boleh dibuka sekali.

## Yang tidak ada di Git

Bobot model, data, dan folder `runs/`. Catatan logit per contoh dari kedua uji disalin ke `research/run_records/`;
isinya nomor baris, label, dan skor, tanpa teks dataset.
