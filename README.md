# Korean single-pass decision research

Proyek inti memakai Qwen3-0.6B, PyTorch, dan LoRA. Fokus riset adalah gated feature update sebelum skor jawaban, bukan membangun backbone bahasa baru.

Tiga varian utama adalah baseline direct scoring, gated feature update, dan parameter-matched MLP. Ablasi identity, gated linear, dan residual MLP menguji aturan update. Pembanding ini dipertahankan agar kontribusi arsitektur bisa dinilai secara adil.

Dataset: KLUE-NLI, KoBEST-SentiNeg (origin-clean), dan Thunder-KoNUBench. Thunder memerlukan akses resmi. Setiap dataset dilatih dan dilaporkan terpisah karena definisi label berbeda.

## Mulai

    python -m pip install -e ".[data,test]"
    python -m pytest -q
    python examples/qwen_synthetic.py

Notebook GPU: notebooks/RTX5050_Research.ipynb. Petunjuk eksperimen: [EXPERIMENT_RUNNER.md](docs/EXPERIMENT_RUNNER.md). Penjelasan arsitektur: [QWEN.md](docs/QWEN.md). Naskah: [main.tex](manuscript/main.tex).

Eksperimen benchmark dan pengukuran GPU belum selesai. Tidak ada jaminan penerimaan Q1 atau peningkatan akurasi. Cakupan inti adalah protokol studi ini, bukan daftar persyaratan universal semua jurnal.
