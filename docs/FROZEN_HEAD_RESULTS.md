# Diagnostik head pada backbone bersama yang dibekukan

## Tujuan dan protokol yang benar-benar dijalankan

Eksperimen ini memisahkan pengaruh head dari perubahan LoRA. Satu checkpoint baseline Qwen3-0.6B dengan LoRA dari pilot sebelumnya dipakai bersama. Bobot Qwen dan LoRA dibekukan, mode evaluasi dipasang, lalu fitur token disimpan satu kali. Model sumber dilepas sebelum training head. Hanya head baru yang diperbarui; label embedding tetap sama.

Data adalah 64 train dan 64 selection SentiNeg yang sama dengan pilot, seimbang kelas dan mempertahankan grup. Test dan calibration tidak dibaca untuk evaluasi ini. Checkpoint LoRA sumber sudah dilatih delapan update pada subset train dan dipilih pada selection yang sama. Maka hasil ini bersyarat pada satu backbone yang telah diadaptasi, bukan generalisasi terhadap semua backbone.

Lima seed head, 42–46, memakai cache yang persis sama. Setiap head dilatih 20 epoch, 160 optimizer update, batch delapan, AdamW, learning rate 0.001, FP32 di CPU. Ini lima seed inisialisasi dan urutan batch head, bukan lima training backbone. Past/future memiliki anggaran dan inisialisasi yang cocok. Head lain menggunakan anggaran hampir sama sesuai protokol utama.

Anggaran diagnostik tetap 20 epoch agar lintasan terakhir dapat dibandingkan; early stopping protokol benchmark utama tetap tersedia. Checkpoint terbaik dipilih dari NLL selection terendah, termasuk epoch nol bila tidak membaik. Hasil epoch terakhir juga disimpan untuk memperlihatkan ketergantungan pada pemilihan checkpoint.

## Hasil selection

| Head | Akurasi checkpoint pilihan, mean ± SD (%) | NLL pilihan, mean | Akurasi epoch terakhir, mean (%) |
|---|---:|---:|---:|
| Ordinary adapter | 92.19 ± 0.00 | 0.179596 | 92.19 |
| Local | 93.44 ± 1.71 | 0.166494 | 93.75 |
| Past | 92.50 ± 0.70 | 0.173585 | 93.44 |
| Future | 93.75 ± 2.71 | 0.155241 | 92.81 |
| LoReFT operator control | 92.19 ± 0.00 | 0.179715 | 91.25 |

Baseline bersama tanpa head tambahan: 84.375% dan NLL 0.441234. Nilai SD adalah simpangan baku antar seed head; bukan confidence interval dan bukan variasi training backbone. Control LoReFT menguji operator dengan penempatan/protokol kita, bukan reproduksi seluruh paper.

Pada checkpoint pilihan, selisih future–past per seed adalah 0, 0, +4.6875, 0, dan +1.5625 poin persentase. Mean +1.25 poin datang dari dua dari lima seed. Pada epoch terakhir, mean selisih menjadi −0.625 poin. Future juga belum menunjukkan keunggulan konsisten terhadap local.

Head dapat mengubah keputusan ketika LoRA ditahan tetap. Namun, data ini belum membuktikan manfaat khusus membaca konteks sesudah token. Pemilihan checkpoint pada selection kecil dapat menghasilkan optimisme; 64 contoh tidak berubah menjadi 320 contoh independen karena lima seed. Tidak ada klaim signifikansi, efek negasi gramatikal, novelty kuat, atau hasil test.

Pilot joint-training sebelumnya memakai delapan update dan learning rate berbeda. Karena itu, perbedaan angka dengan pilot tersebut tidak membuktikan bahwa membekukan backbone lebih baik daripada melatih bersama.

## Bukti dan cara mengulang

- Hasil lengkap: runs/frozen_sentineg_repeats/report.json, summary.csv, per_seed.csv, dan SUMMARY.md.
- Cache fitur CPU FP32: runs/frozen_sentineg_heads/features.pt, sekitar 30.8 MiB.
- Bobot sumber dan cache diperiksa agar tidak berubah; setiap checkpoint head menyimpan identitas sumber, cache, data, dan konfigurasi.
- Source checkpoint SHA256: db3fe80edbb8f71a286d28c765d08f255b58d0d9bec1a8aea252ce1397efd5d6.
- Feature cache SHA256: d1cbaafd4be915c8802349fb1e0c0d9b17d2960c94ab8562eb0e9e532c42f4a5.
- Fitur baseline direplay terhadap logits model penuh. Tes unit mencakup opsi ragged, padding, frozen gradients, metadata cache, NaN, dan save/reload head.

Perintah dan nama file baru dijelaskan di EXPERIMENT_RUNNER.md. File checkpoint/cache tidak dimasukkan ke Git karena besar; kode dan ringkasan ini tetap dapat ditinjau.

## Implikasi penelitian

Eksperimen ini menyelesaikan pemeriksaan pengaruh head pada satu backbone bersama. Ia belum menyelesaikan kebutuhan independent test, training full-data beberapa seed backbone, anotasi konstruksi Korea, dan pengukuran RTX 5050. Sebelum benchmark mahal, tetapkan konfigurasi dan kriteria keberhasilan tanpa terus menyesuaikan diri pada selection kecil ini. Arah konteks yang tidak konsisten harus tetap dilaporkan.

Verifikasi tambahan sudah selesai: kelima head checkpoint pilihan seed 42 dipasang kembali pada model penuh. Semua 64 prediksi selection per head sama dengan hasil cache. Selisih logits absolut terbesar 0.0000023842 dan bobot sumber tidak berubah. Bukti: runs/frozen_sentineg_heads/full_model_replay.json. Replay model penuh ini dilakukan pada seed pertama, bukan seluruh 25 checkpoint.
