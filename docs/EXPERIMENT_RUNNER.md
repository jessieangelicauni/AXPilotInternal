> Entry point pertama adalah scripts/run_screening.py dan notebooks/Screening.ipynb; lihat SCREENING.md. Panduan di bawah khusus benchmark final, bukan screening.

# Runner aktif

Gunakan panduan FULL_DATA_RUN.md dan konfigurasi configs/frozen_study.json. CLI utama scripts/run_efficiency_study.py melatih head pada fitur Qwen asli yang dibekukan, dengan empat fraksi train dan lima seed. Tuning pada fraksi terkecil; test dikunci sampai pilihan disegel.

    python scripts/run_efficiency_study.py --run-dir runs/frozen_data_gpu --device cuda --threads 4
    python scripts/study_status.py --run-dir runs/frozen_data_gpu
    python scripts/summarize_efficiency_study.py --run-dir runs/frozen_data_gpu

CPU memakai --device cpu dan folder terpisah. Resume otomatis memakai checkpoint aman terbaru; perubahan data/config ditolak. --recover-stale-lock hanya dipakai jika proses sebelumnya benar-benar mati. Notebook aktif Empirical_Efficiency.ipynb.

Script pilot lama tetap diagnostik kecil; notebook RTX5050_Research.ipynb dan runner research/archive/run_lora_comparison.py merekam studi terdahulu. Jangan dipakai sebagai benchmark aktif. Data besar dan checkpoint tidak ikut Git; ikuti NEW_LAPTOP.md untuk laptop baru.
