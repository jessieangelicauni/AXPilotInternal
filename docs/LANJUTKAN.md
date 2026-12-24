# Melanjutkan di laptop lain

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

## 3. Jalankan uji koherensi

**Disarankan, dengan GPU.** Mulai dari awal agar semua angka berasal dari satu perangkat:

    python scripts/run_coherence_test.py --device cuda

Bobot (sekitar 6 GB) dan data diunduh otomatis. Bila terputus, jalankan perintah yang sama lagi. Hasil akhir ada di
`runs/coherence_test/report.json`. Kecukupan memori 8 GB untuk model 2B belum diukur.

**Tanpa GPU.** Lanjutkan catatan parsial dari CPU cloud:

    python scripts/run_coherence_test.py --run-dir research/run_records/coherence_test

## 4. Ukur kecepatan RTX 5050

    python scripts/run_study.py speed

Langkah training lain diblokir karena arah memori kata gagal; lihat [WORD_MEMORY.md](WORD_MEMORY.md).
`research/budget/study_budget.py` menghitung ulang jam studi dari kecepatan yang terukur.

## Yang tidak ada di Git

Bobot model, data, dan folder `runs/`. Catatan logit per contoh dari kedua uji disalin ke `research/run_records/`;
isinya nomor baris, label, dan skor, tanpa teks dataset.
