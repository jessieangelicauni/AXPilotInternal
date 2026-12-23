# PRD: Studi efisiensi empiris

## Tujuan

Mengukur kapan head kecil pada Qwen3-0.6B asli yang dibekukan cukup untuk keputusan bahasa Korea dibandingkan LoRA. Fokus baru adalah trade-off kualitas dan seluruh biaya adaptasi, tanpa klaim mekanisme neural baru.

## Metode inti

Original readout tanpa training, linear classifier, ordinary adapter, LoReFT operator control, dan LoRA. Jalur frozen utama tidak boleh mengandung LoRA terlatih. Semua memakai prompt dan partisi data yang sama. Detail konfigurasi, tuning, endpoint, dan akuntansi biaya ada di EMPIRICAL_STUDY.md.

## Data

SentiNeg origin-clean sebagai task utama dan KLUE-NLI sebagai replikasi sekunder. Train, selection, calibration, dan test tetap terpisah. Thunder berakses terbatas tidak menjadi kebutuhan inti.

## Hasil yang dibutuhkan

Full-data matched-seed quality comparison, interval selisih, calibration metrics, biaya cold-start dan amortized terpisah, cache/checkpoint bytes, peak memory, dan latency inferensi penuh pada RTX 5050. Kesamaan akurasi rata-rata bukan bukti equivalence.

## Yang sudah tersedia

Qwen tanpa LoRA, classifier linear, frozen feature cache dan head fitting, serta trainer LoRA PyTorch. Diagnostik lama disimpan sebagai bukti pengembangan; directional gate tidak lagi menjadi hipotesis utama. Pilot baru bukan hasil test.

## Yang masih harus dibuat atau dijalankan

Runner head full-data, evaluator final, profiling prompt baru, dan notebook aktif sudah tersedia. Benchmark CPU sedang berjalan; hasil final serta pengukuran RTX 5050 dan peak memory terisolasi belum tersedia. Detail keterbatasan akuntansi biaya ada di FULL_DATA_RUN.md. Resource fit dan penerimaan jurnal tidak dijamin.
