# Pilot Qwen asli tanpa LoRA

Eksekusi CPU FP32 selesai pada 64 train dan 64 selection SentiNeg, seed 42, 20 epoch/160 update per head. Test dan calibration tidak dievaluasi. Checkpoint dipilih dengan selection NLL minimum, bukan akurasi maksimum.

Qwen asli memiliki 596,049,920 parameter; seluruhnya beku, tanpa satu pun modul LoRA. Cache baseline direplay terhadap full forward. Semua head berawal dengan skor original readout yang sama.

| Metode | Parameter dilatih | Akurasi selection pilihan (%) | NLL selection pilihan | Epoch pilihan | Akurasi epoch terakhir (%) |
|---|---:|---:|---:|---:|---:|
| Original readout | 0 | 53.12 | 1.884569 | 0 | 53.12 |
| linear | 2,050 | 92.19 | 0.139091 | 14 | 95.31 |
| adapter | 32,768 | 95.31 | 0.128425 | 19 | 82.81 |
| loreft | 32,784 | 95.31 | 0.137949 | 17 | 60.94 |

Source load: 1.89 detik. Ekstraksi fitur/penyimpanan/cache release: 114.39 detik. Cache: 32,261,787 bytes (30.77 MiB).
Head fitting termasuk evaluasi selection dan penyimpanan: linear 1.80 detik, adapter 3.18 detik, loreft 3.40 detik.

Waktu ini bukan benchmark: full pytest berjalan bersamaan di CPU. Phase subtotal juga mengecualikan persiapan data, cache reload, dan baseline evaluation. Tidak ada klaim speedup, peak RAM, GPU fit, atau konsumsi energi. Ekstraksi fitur harus dibawa ke biaya utama; waktu head saja menyesatkan bila disebut seluruh biaya training.

Linear classifier yang sederhana sudah bisa belajar pada fitur asli tanpa fitted LoRA dalam subset ini. Ini alasan untuk mengevaluasi pembanding sederhana secara penuh, bukan bukti keunggulan metode atau novelty. Selection telah diamati berulang dan hasilnya optimistis. Ordinary adapter dan LoReFT berubah cukup besar pada epoch terakhir; checkpoint selection/early stopping perlu dikontrol.

Tidak membandingkan angka ini langsung dengan pilot LoRA lama: jumlah update, learning rate, dan protokol berbeda. Lima seed head pada sumber LoRA lama juga tidak digabungkan dengan seed baru ini.

Source/cache identity dan tensor-version checks lulus; tidak ditemukan sumber gradient atau nilai nonfinite dalam skenario ini. Cache source_checkpoint_sha256 merujuk checksum metadata source.json, bukan hash seluruh bobot model atau checkpoint LoRA terlatih. Model asli ditentukan oleh commit Qwen yang dipin.

Bukti lokal: runs/efficiency_original_qwen/report.json, source.json, baseline_selection.json, serta setiap folder linear/adapter/loreft. File besar tetap diabaikan Git.

Cara mengulang: python scripts/run_efficiency_pilot.py --output runs/efficiency_original_qwen_new

Protokol benchmark berikutnya ada di EMPIRICAL_STUDY.md. Runner head full-data dengan early stopping/resume, evaluator final linear, serta profiling terintegrasi masih perlu diselesaikan.
