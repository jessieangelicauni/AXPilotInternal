> Sebelum benchmark final ini, gunakan mode screening train/selection pada SCREENING.md dan notebooks/Screening.ipynb. Runner benchmark lengkap tetap membuka calibration/test setelah seal; bukan entry point screening.

# Menjalankan studi frozen-feature

Notebook aktif: notebooks/Empirical_Efficiency.ipynb. Panduan instalasi dan pengunduhan ada di NEW_LAPTOP.md. Protokol ilmiah ada di EMPIRICAL_STUDY.md.

    python scripts/run_efficiency_study.py --run-dir runs/frozen_data_gpu --device cuda --threads 4
    python scripts/study_status.py --run-dir runs/frozen_data_gpu

CPU dipilih eksplisit dengan --device cpu dan folder runs/frozen_data_cpu. Runner aktif hanya melatih head linear/adapter/LoReFT. Original readout tidak dilatih. Tidak ada LoRA training atau implicit device fallback.

Default memakai dua task, empat fraksi dan lima seed: 120 kondisi terpilih ditambah 12 trial tuning = 132 trial head unik. Qwen diencode sekali untuk train/selection dan sekali untuk calibration/test setelah seal; tidak ada backward ke backbone. Dataset penuh dipakai pada kondisi 100%.

Cache final-vector disimpan per batch dengan checksum dan identitas. Head memakai Trainer early stopping/checkpoint/resume yang sama. Untuk resume setelah proses berhenti tertib, ulangi perintah yang sama. Partial checkpoint terbaru dapat dipakai; konfigurasi atau data berbeda ditolak.

Setelah laptop/proses mati paksa, periksa PID dalam active.lock. --recover-stale-lock hanya membuang lock bila PID lama tidak hidup, melalui psutil. Jangan jalankan dua proses dalam folder sama. Run CPU dan GPU tidak dicampur karena biaya dan identitas perangkat berbeda.

    python scripts/summarize_efficiency_study.py --run-dir runs/frozen_data_gpu

Ringkasan menolak run belum selesai. Output: comparison.csv, COMPARISON.md, learning curve SVG/PNG, final_results.json, serta adapter_minus_linear.json per task. Grafik SD antar-seed bukan confidence interval. Semua seed dan fraksi test dilaporkan; hasil terbaik pada test tidak memilih konfigurasi.

Latency input baru hanya diprofil sekali per arsitektur (100% seed 42 dan readout), bukan pada seluruh kondisi. Cache time bukan deployment latency. Biaya fase merupakan subtotal, memori CPU peak lifetime bukan peak fase, dan runtime target/GPU fit belum terbukti. Lihat protokol untuk batas lengkap.

Run lama runs/full_efficiency_cpu dihentikan pengguna pada 1.792 fitur SentiNeg, nol training selesai. Folder itu tetap dipertahankan dan bukan folder studi aktif. Kode lama berada di research/archive; jangan gunakan arsip untuk menjalankan studi baru. Benchmark baru belum dimulai oleh perubahan implementasi ini.
