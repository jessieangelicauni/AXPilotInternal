# PRD studi inti

Tujuan studi adalah menguji apakah gated feature update meningkatkan keputusan bahasa Korea dibanding scorer langsung dan matched MLP pada Qwen3-0.6B dengan LoRA.

Implementasi wajib studi ini: validasi input dan bentuk tensor, pemeriksaan NaN/Inf, tiga varian utama, ablasi aturan update, cross-entropy, AdamW, gradient accumulation, mixed precision, gradient checkpointing, early stopping, checkpoint best/last/partial, resume, dan provenance.

Evaluasi inti memakai tiga dataset secara terpisah, split bebas kebocoran, calibration terpisah, lima seed yang cocok, metrik accuracy/NLL/Brier/ECE, confidence interval berbasis seed/grup, serta pengukuran memori/waktu pada GPU. Pengaturan eksperimen harus dibekukan sebelum test.

Kriteria penyelesaian penelitian: hasil nyata pada test, perbandingan yang terkontrol, analisis kegagalan, biaya GPU terukur, serta laporan yang dapat direproduksi. Kode dan tes sintetis saja tidak memenuhi kriteria ini. Thunder menunggu izin akses. Penerimaan jurnal dan besarnya perbaikan tidak bisa dijanjikan.

Jalur encoder lain, fusion terpisah, full fine-tuning, selective prediction, studi multilingual/OOD, dan migrasi checkpoint prototipe tidak termasuk produk.
