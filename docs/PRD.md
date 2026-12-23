# PRD: Frozen Qwen dan ukuran data training

Tujuan: menguji kapan classifier sederhana cukup dan apakah adapter membantu pada 10%, 25%, 50%, serta 100% train Korea. Qwen3-0.6B tetap beku; hanya head dilatih. Kontribusi empiris, bukan arsitektur baru.

Metode wajib: original readout, linear classifier, ordinary adapter, kontrol LoReFT. Task: SentiNeg origin-clean dan KLUE-NLI, dilaporkan terpisah. Lima seed cocok dengan subset grup bertingkat; grup KLUE dapat berlabel campuran. Selection/calibration tetap penuh dan terpisah; persentase hanya merujuk training.

Tuning hanya pada 10% train seed 42, tiga learning rate, lalu rate tetap untuk semua kondisi. Default cap 10 epoch, patience tiga, AdamW, FP32, checkpoint/resume. Total 132 trial head unik termasuk tuning, bukan training backbone. Primary: adapter versus linear pada SentiNeg 10% test accuracy. Semua pilihan disegel sebelum test.

Keluaran: learning curve kualitas/kalibrasi, SD, CI primer, jumlah parameter, cache/training cost, latency prompt baru, serta batas resource. Target runtime singkat perlu diukur; RTX5050 belum diuji.

Runner, notebook, subset, evaluator, summary dan unit/integration test diimplementasikan. Benchmark baru belum dijalankan. Run LoRA lama dihentikan dan hanya menjadi arsip. Protokol lengkap: EMPIRICAL_STUDY.md.

## Tahap screening lebih dahulu

Mode screening terpisah telah dibuat: linear versus adapter, 10/100% train, tiga seed, dua task, learning rate tetap 0.001, selection saja. Tidak ada temperature fitting atau akses prepared calibration/test. Ringkasan dipakai untuk memutuskan kelayakan arah sebelum benchmark final. Detail SCREENING.md; screening nyata GPU belum dijalankan.
