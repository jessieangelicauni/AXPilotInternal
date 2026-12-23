# Korean classification with frozen Qwen features

> Langkah berikutnya: [screening train/selection terlebih dahulu](docs/NEXT_STEPS.md). Mode screening khusus belum dibuat. Runner/notebook di bawah menjalankan benchmark lengkap hingga calibration/test; jangan dipakai untuk screening.

Fokus aktif: ukuran data training dan kompleksitas classifier kecil pada Qwen3-0.6B yang sepenuhnya dibekukan. Metode: original readout, linear classifier, ordinary adapter, dan kontrol operator LoReFT. Tidak ada training LoRA pada runner aktif.

KoBEST-SentiNeg dan KLUE-NLI diuji terpisah pada 10%, 25%, 50%, 100% train serta lima seed. Subset menjaga grup dan bertingkat. Label selection/calibration tetap penuh, sehingga persentase bukan seluruh anggaran anotasi. Tuning memakai fraksi terkecil saja sebelum test disegel.

    python -m pip install -e ".[data,test]"
    python scripts/download_qwen.py
    python scripts/prepare_data.py --dataset sentineg
    python scripts/prepare_data.py --dataset klue
    python -m pytest -q
    python scripts/run_efficiency_study.py --run-dir runs/frozen_data_gpu --device cuda --threads 4

Perintah CUDA membutuhkan PyTorch CUDA dan tidak fallback ke CPU. Untuk CPU, gunakan --device cpu dan folder runs/frozen_data_cpu. Source weights dan data memerlukan cache lokal yang disiapkan oleh perintah sebelumnya. Notebook aktif: notebooks/Empirical_Efficiency.ipynb.

    python scripts/study_status.py --run-dir runs/frozen_data_gpu
    python scripts/summarize_efficiency_study.py --run-dir runs/frozen_data_gpu

Ringkasan menolak studi yang belum selesai. Semua fitting/tuning selesai sebelum calibration/test dievaluasi. Grafik SVG/PNG dan comparison.csv memakai hasil test aktual, bukan pilot.

Panduan laptop baru: [NEW_LAPTOP.md](docs/NEW_LAPTOP.md). Protokol: [EMPIRICAL_STUDY.md](docs/EMPIRICAL_STUDY.md). PRD: [PRD.md](docs/PRD.md). Cara run/resume: [FULL_DATA_RUN.md](docs/FULL_DATA_RUN.md). Status verifikasi: [VERIFICATION.md](VERIFICATION.md).

Run CPU LoRA lama telah dihentikan pengguna; data/cache tetap disimpan lokal. Runner lama ada di research/archive. Hasil pilot sebelumnya tetap menjadi catatan historis dan tidak membuktikan manfaat metode pada studi baru. Tidak ada benchmark baru atau pengukuran RTX5050 yang sudah selesai. Tidak ada klaim arsitektur baru, runtime terjamin, atau penerimaan jurnal.

Kode/dokumen disimpan Git; data/, artifacts/, runs/ dan checkpoint besar tidak ikut Git. Di laptop lain, unduh sumber resmi kembali. Naskah manuscript/main.tex dan PDF memakai format IEEE dua kolom; hasil ilmiah tetap pending.
