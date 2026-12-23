> Langkah pertama: screening train/selection pada SCREENING.md. Benchmark final pada tabel berikut tetap terpisah.

# Cakupan studi aktif

| Komponen | Implementasi |
|---|---|
| Qwen asli tanpa LoRA | Frozen source dan zero-backbone-gradient check |
| Head linear/adapter/LoReFT | Hanya parameter head dilatih |
| Train 10/25/50/100% | Prefix grup bertingkat, mixed-label groups didukung |
| Lima seed | Subset/init/order, sama antar-head |
| Tuning rendah data | Fraksi terkecil, seed pertama; rate tetap |
| Early stopping/checkpoint/resume | Trainer dan trial identity |
| Calibration/test | Terpisah dan dibuka setelah seal |
| Tabel/grafik | Hasil aktual saja; run belum selesai ditolak |
| Runtime/GPU fit/hasil full benchmark | Belum diverifikasi |

Catatan studi gate dan LoRA terdahulu ada pada dokumen hasil pilot serta research/archive. Itu bukan hipotesis atau protokol aktif. Klaim kontribusi empiris menunggu benchmark baru.

## Screening yang sudah diimplementasikan

Runner/config terpisah, hanya linear/adapter dan 10/100% train dengan tiga seed. Tidak ada temperature fitting atau evaluator final. Shared head training dipindah ke src/korean_decision/head_training.py; checkpoint/resume tetap sama. Tes screening memasang jebakan pada prepared calibration/test dan fungsi evaluator final. Screening data asli/GPU belum dijalankan.
