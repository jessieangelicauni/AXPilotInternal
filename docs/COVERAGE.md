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
