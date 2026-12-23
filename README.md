# Korean decision research: empirical efficiency

Studi ini membandingkan head kecil pada Qwen3-0.6B asli yang dibekukan dengan LoRA untuk keputusan bahasa Korea. Tujuannya mengukur kualitas prediksi dan seluruh biaya adaptasi. Tidak ada klaim arsitektur baru atau jaminan penerimaan jurnal.

Protokol utama: [EMPIRICAL_STUDY.md](docs/EMPIRICAL_STUDY.md). Kebutuhan produk riset: [PRD.md](docs/PRD.md). Status eksekusi: [VERIFICATION.md](VERIFICATION.md).

Metode inti: original readout, linear classifier, ordinary adapter, LoReFT operator control, dan LoRA. SentiNeg origin-clean menjadi task utama; KLUE-NLI replikasi sekunder. Label dan skor kedua task tidak digabungkan. Future/past gate disimpan sebagai diagnostik terdahulu.

    python -m pip install -e ".[data,test]"
    python -m pytest -q
    python scripts/run_efficiency_pilot.py --output runs/efficiency_original_qwen_new

Perintah pilot memerlukan data SentiNeg yang telah disiapkan dan bobot resmi pada cache lokal. Ia memuat Qwen asli tanpa LoRA, mengekstrak fitur sekali, dan melatih linear/adapter/LoReFT di CPU pada 64 train dan 64 selection. Ia tidak membaca test/calibration. Folder output harus baru. Ini diagnostik correctness, bukan benchmark efisiensi lengkap.

Runner full-data, cache final-vector resumable, early stopping/resume head, evaluator final linear, dan profiler prompt baru telah ditambahkan. Perbandingan CPU lengkap sedang berjalan; hasil belum selesai. Panduan: [FULL_DATA_RUN.md](docs/FULL_DATA_RUN.md). Notebook aktif: notebooks/Empirical_Efficiency.ipynb. Notebook RTX5050_Research.ipynb merekam eksperimen gate terdahulu. Pengukuran GPU dan peak memory per fase belum tersedia.

Detail data: docs/DATASETS.md. Hasil lama: docs/PILOT_RESULTS.md dan docs/FROZEN_HEAD_RESULTS.md. Angka selection lama tidak menjadi hasil test atau bukti keunggulan arah konteks.

Naskah manuscript/main.tex telah diselaraskan dengan studi empiris; hasil akhir masih pending. Progres eksperimen lokal tidak otomatis berpindah melalui Git; cache, data, dan checkpoint tetap terpisah.

Pilot pertama dari Qwen asli sudah selesai: [EFFICIENCY_PILOT.md](docs/EFFICIENCY_PILOT.md). Hasil selection dan waktu diagnostik tidak menjadi klaim benchmark.

Panduan clone, CUDA, unduh model, dan menjalankan di laptop lain: [NEW_LAPTOP.md](docs/NEW_LAPTOP.md).
