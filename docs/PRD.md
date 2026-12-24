# PRD aktif: FFN and Sigmoid Attention Classifier

Nama layer dan API mengikuti [TERMINOLOGY.md](TERMINOLOGY.md).
Implementasi dan batasnya: [ATTENTION_CLASSIFIER.md](ATTENTION_CLASSIFIER.md).

Tujuan: menguji apakah Attention-based Residual Update membantu keputusan Korea
dibanding Linear Classifier, MLP Classifier, Attention Pooling Classifier, dan
Bottleneck FFN with Auxiliary Supervision pada Frozen Qwen Backbone yang sama.
Default: hidden size 1024, FFN size 32, tiga kelas, 77.862 parameter head.
Negation/predicate token classification dan attention supervision hanya memakai
anotasi training; forward tidak menerima anotasi.

Kriteria implementasi: validasi tensor, pemeriksaan NaN/Inf, gradien finite,
backbone beku/eval, checkpoint head, kontrol supervisi bersama, serta ablasi
attention learned/uniform/shifted. Biaya GPU, manfaat pada data Korea nyata,
dan perbedaan dari metode terdahulu masih harus diperiksa.

## PRD studi empiris sebelumnya

# PRD: Frozen Qwen dan ukuran data training

Tujuan: menguji kapan classifier sederhana cukup dan apakah LoReFT membantu pada 10%, 25%, 50%, serta 100% train Korea. Qwen3-0.6B tetap beku; hanya head dilatih. Kontribusi empiris, bukan arsitektur baru.

Metode wajib: original readout, linear classifier, kontrol LoReFT. Task: SentiNeg origin-clean dan KLUE-NLI, dilaporkan terpisah. Lima seed cocok dengan subset grup bertingkat; grup KLUE dapat berlabel campuran. Selection/calibration tetap penuh dan terpisah; persentase hanya merujuk training.

Tuning hanya pada 10% train seed 42, tiga learning rate, lalu rate tetap untuk semua kondisi. Default cap 10 epoch, patience tiga, AdamW, FP32, checkpoint/resume. Total 88 trial head unik termasuk tuning, bukan training backbone. Primary: LoReFT versus linear pada SentiNeg 10% test accuracy. Semua pilihan disegel sebelum test.

Keluaran: learning curve kualitas/kalibrasi, SD, CI primer, jumlah parameter, cache/training cost, latency prompt baru, serta batas resource. Target runtime singkat perlu diukur; RTX5050 belum diuji.

Runner, notebook, subset, evaluator, summary dan unit/integration test diimplementasikan. Benchmark baru belum dijalankan. Run LoRA lama dihentikan dan hanya menjadi arsip. Protokol lengkap: EMPIRICAL_STUDY.md.

## Tahap screening lebih dahulu

Mode screening terpisah telah dibuat: classifier linear, 10/100% train, tiga seed, dua task, learning rate tetap 0.001, selection saja. Tidak ada temperature fitting atau akses prepared calibration/test. Ringkasan dipakai untuk memutuskan kelayakan arah sebelum benchmark final. Detail SCREENING.md; screening nyata GPU belum dijalankan.
