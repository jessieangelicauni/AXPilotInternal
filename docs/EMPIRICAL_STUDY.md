> Sebelum benchmark final ini, gunakan mode screening train/selection pada SCREENING.md dan notebooks/Screening.ipynb. Runner benchmark lengkap tetap membuka calibration/test setelah seal; bukan entry point screening.

# Studi ukuran data dan kompleksitas classifier pada Qwen beku

## Pertanyaan dan batas kontribusi

Apakah classifier linear sudah cukup untuk keputusan bahasa Korea, dan apakah ordinary adapter atau kontrol LoReFT membantu ketika ukuran training berubah? Qwen3-0.6B asli sepenuhnya dibekukan. Kontribusi yang dituju adalah temuan empiris terkontrol, bukan arsitektur baru atau keunggulan atas fine-tuning yang tidak diuji.

LoRA tidak menjadi metode dalam runner aktif. Runner sebelumnya diarsipkan pada research/archive/run_lora_comparison.py; proses CPU lama telah dihentikan pengguna. Cache lama tidak dihapus, tetapi studi aktif memakai folder baru agar protokol tidak tercampur.

## Metode dan data

Empat metode: original readout tanpa training, linear classifier, ordinary residual MLP adapter rank 16, dan kontrol operator LoReFT rank 16. Linear mulai dari salinan label embedding Qwen dengan bias nol. Adapter/LoReFT mulai sebagai identity. Readout adapter/LoReFT tetap beku. Tidak ada backward ke Qwen. Jumlah parameter head berbeda dan dilaporkan, bukan dianggap sama.

SentiNeg origin-clean menjadi task utama: 2.928 train, 400 selection, 325 calibration, 397 test. KLUE-NLI menjadi replikasi task terpisah: 20.000 train, 2.502 selection, 2.496 calibration, 3.000 test. Kedua label tidak digabungkan. Semua data train yang boleh dipakai masuk kondisi 100%; 396 source originals SentiNeg yang dikeluarkan untuk origin-clean tetap dicatat sebagai unused.

## Subset training

Fraksi nominal 10%, 25%, 50%, 100%; seed 42–46. Fungsi nested_subsets hanya menerima split train. Urutan grup deterministik menjaga proporsi kelas secara pendekatan, mendukung grup KLUE dengan label campuran, dan memilih prefix grup utuh. Ukuran aktual dapat melebihi target karena grup tidak dipotong dan semua kelas harus hadir. Manifest mencatat ID, jumlah contoh, grup, dan label per kondisi.

Dalam seed yang sama, subset kecil selalu berada dalam subset yang lebih besar. Semua metode memakai subset yang sama. Pada 100%, semua seed memakai seluruh train yang sama; seed masih mengubah head dan urutan batch. Pada fraksi kecil, seed juga mengubah pemilihan grup, sehingga SD mencakup sampling subset dan training. Ini bukan pemisahan kausal sumber variasi tersebut.

Seluruh input train/selection boleh diencode sekali tanpa memakai target sebagai input model. Label supervised hanya digunakan sesuai subset training dan selection. Selection dan calibration tetap penuh pada setiap fraksi: klaim 10% hanya persentase training, bukan pengurangan 90% seluruh biaya anotasi. Total label training + selection + calibration harus dilaporkan jika membahas biaya label.

## Tuning dan training

Untuk setiap task dan head, tiga learning rate (0.0001/0.0003/0.001) diuji hanya pada subset terkecil, seed 42, dengan selection NLL. Rate terpilih dipakai tetap untuk semua fraksi dan seed. Tidak memilih rate memakai subset 100% lalu mengklaim kondisi rendah data sebagai protokol label murni. Seed 42 merupakan seed tuning; ringkasan seed 43–46 juga disediakan sebagai pemeriksaan sensitivitas.

Default: AdamW, batch delapan, clipping satu, cap 10 epoch, patience tiga, checkpoint tiap 20 update, FP32. Best dipilih selection NLL, last/partial menyimpan optimizer, RNG, dan urutan batch. Folder/trial identity menolak resume dengan konfigurasi, subset, cache, atau metode berbeda.

Matriks utama mempunyai 2 task × 3 head trainable × 4 fraksi × 5 seed = 120 fitting terpilih. Dua trial tuning tambahan per task/head menambah 12, sehingga ada 132 trial head unik. Ini bukan 132 training backbone. Original readout dievaluasi sekali per task dan menjadi garis pembanding tetap di semua fraksi.

## Evaluasi final dan statistik

Seluruh fitting/tuning selesai sebelum selected_models.json menyegel pilihan. Cache calibration/test dibuat setelah seal. Temperature scalar positif dipasang hanya pada calibration, terpisah per checkpoint. Test mengevaluasi semua kondisi yang telah ditetapkan tanpa memilih ulang metode, fraksi, epoch, atau learning rate.

Primary comparison adalah ordinary adapter minus linear pada test accuracy SentiNeg di nominal 10% train. Resampling pasangan seed dan grup menghasilkan interval 95%. Fraksi lain, kontrol LoReFT, dan KLUE adalah analisis sekunder deskriptif; tidak ada klaim p-value atau multiplicity-adjusted significance. Lima seed dan test kecil membatasi presisi. Tidak ada hipotesis equivalence dengan LoRA atau margin non-inferiority lama.

Laporan mencakup accuracy, macro-F1, raw/calibrated NLL, Brier, ECE, SD antar-seed, serta learning curve. Tidak mengklaim pemulihan scope gramatikal tanpa anotasi manusia. Subset test tidak digunakan sebagai dasar tuning atau penambahan mekanisme baru setelah hasil dilihat.

## Efisiensi dan target waktu

Encoding full input hanya sekali per fase cache, terpisah dari fitting head. Cache menyimpan final vector FP32, bukan semua token. Semua fraksi/seed berbagi fitur sumber yang sama. Cold-start satu konfigurasi membawa seluruh cache cost; amortized seluruh studi menyatakan biaya cache bersama sekali. Waktu head saja bukan seluruh biaya.

Latency deployment tetap memerlukan Qwen pada input baru. Diukur lima warm-up dan 20 input batch satu, sekali per arsitektur memakai checkpoint 100% seed 42 dan original readout. Profiling tidak diulang pada semua 120 kondisi karena bentuk komputasinya sama; ini harus dinyatakan. Wrapper juga menghitung original scorer sebelum head, dan overhead itu termasuk waktu.

Waktu fase cache merupakan subtotal, belum semua hashing/reload/orchestration. Sessions trial mencakup construction, selection dan checkpoint. Peak RAM adalah peak lifetime proses bila tersedia, bukan peak terisolasi per fase; GPU counters tidak membuktikan seluruh memori sistem. Target di bawah satu hari GPU adalah tujuan operasional, belum hasil pengukuran atau jaminan. Tidak ada automatic deadline yang mengurangi data atau memilih hasil cepat secara bias. Fit RTX 5050 8GB masih perlu diuji.

## Implementasi aktif

- configs/frozen_study.json: seluruh matriks dan anggaran.
- src/korean_decision/subsets.py: urutan grup dan subset bertingkat.
- scripts/run_efficiency_study.py: hanya frozen heads, tuning, resume, seal, calibration/test, dan profiling.
- scripts/study_status.py: progres trial/cache aktual.
- scripts/summarize_efficiency_study.py: tabel CSV/Markdown dan grafik SVG/PNG.
- notebooks/Empirical_Efficiency.ipynb: notebook aktif; default CUDA dengan folder baru.

Implementasi diuji dengan data/bobot uji kecil. Benchmark baru belum dijalankan, dan hasil pilot sebelumnya bukan hasil studi ini. Model source dipin; metode linear/MLP/LoReFT sudah dikenal. Penerimaan jurnal bergantung pada kualitas temuan dan batas klaim, bukan nama metode atau format IEEE.

## Audit subset sumber yang sudah dijalankan

Ukuran aktual seed 42 berikut berasal dari train resmi yang telah disiapkan, bukan hasil model. Seed lain juga diperiksa; 100% selalu mencakup seluruh prepared train.

| Dataset | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| kobest_sentineg | 293 | 732 | 1464 | 2928 |
| klue_nli | 2000 | 5001 | 10000 | 20000 |
