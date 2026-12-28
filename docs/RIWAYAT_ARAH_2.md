# Riwayat arah riset, lanjutan: 25 sampai 27 Desember 2026

**Status 27 Desember 2026, 18:15 WIB: satu temuan bertahan dan sedang ditulis sebagai paper. Uji penguatnya masih berjalan.**
Nomor 1 sampai 17 ada di `docs/RIWAYAT_ARAH.md` pada branch `claude/project-thread-lcrq58`.
Kecuali disebut lain, akurasi di bawah berasal dari satu kali latihan (seed 0) pada soal Korea dari KMMLU dan KoBEST.

## Yang sedang dikerjakan

**Temuan:** model yang dipotong sampai separuh lapisan atau kurang bisa gagal belajar menjawab dengan huruf A/B/C/D.
Model yang sama tetap bisa belajar kalau yang dinilai isi pilihannya, dalam satu kali baca.

| Model, lapisan yang disimpan | Huruf | Isi |
|---|---|---|
| Qwen3-1.7B, 14 dari 28 | 40,3 | 67,1 |
| Qwen3.5-4B, 12 dari 32 | 47,8 | 76,3 |
| Qwen3.5-4B, 8 dari 32 | 39,7 | 57,4 |
| Qwen3.5-2B, 12 dari 24 | 72,1 | 75,0 |
| Qwen3-0.6B, utuh | 62,9 | 62,2 |
| Qwen3.5-0.8B, utuh | 71,4 | 65,7 |

- Tebakan acak sekitar 40. Angka lengkap, uji bantahan, dan batasannya: [RESULTS.md](../research/content_readout/RESULTS.md).
- Cara membaca isi pilihan dan pemotongan lapisan **bukan** hal baru. Yang diklaim adalah perbandingannya pada model terpotong.
- Preprint terdekat: arXiv 2612.27951, 2610.17175, 2605.07271, dan 2611.16321.
- Uji penguat: 33 latihan, seed 1 sampai 3, data uji tertutup, ditambah EXAONE dan HyperCLOVA X. Aturannya di [confirm_content.json](../configs/confirm_content.json).
- Kalau efeknya hanya ada di Qwen, klaim dibatasi ke Qwen. Kalau gagal di kedua keluarga Qwen, ide ini berhenti.

**Sudut penerapan (disetujui 27 Desember):** keputusan singkat dengan kategori yang belum dilatihkan. Uji saringannya lolos, uji sebenarnya belum
dijalankan: [hasil](../research/application/RESULTS.md), [aturan](../configs/application.json).

## Arah yang sudah dihentikan

| No. | Arah | Hasil utama | Kenapa berhenti |
|---|---|---|---|
| 18 | Ingatan jarak jauh setelah LoRA | Kerugian tambahan +0,004 dan -0,024; syaratnya +0,03 | Kerusakan yang diduga tidak ada |
| 19 | Memori attention yang menyesuaikan diri | Bahasa Korea kehilangan lebih sedikit daripada Inggris | Mekanismenya sudah ada di preprint |
| 20 | Keandalan keputusan pada soal asli Korea | Jawaban berubah 52% pada Qwen3.5-4B, 28% pada model yang disetel untuk Korea | Penyetelan biasa sudah banyak memperbaikinya |
| 21 | Model 4B mengajari model 0.8B | Label biasa 64,4; diajari guru 64,2 | Tidak menambah akurasi |
| 22 | Apakah penyetelan Korea hanya menaikkan dataset yang dilatih | 75% kenaikannya ikut ke dataset lain | Dugaan awal tidak didukung |
| 23 | Arti kata dalam dua kalimat (WiC) | Rancangan baru 71,7; latihan biasa 69,9; KLUE-RoBERTa base 85,0 | Kalah jauh dari encoder Korea |
| 24 | Penggabungan memori antaropsi | Dilihat bersama 8,2 poin lebih buruk daripada dibaca sendiri | Tidak ada nilai tambah |
| 25 | Kecocokan opsi dengan memori soal | 63,1; latihan biasa 65,0 | Kalah dari latihan biasa |
| 26 | Opsi membaca memori opsi saingan | 62,8; latihan biasa 64,8 | Kalah dari latihan biasa dan cara yang sudah terbit |
| 27 | Lapisan recurrent membaca dua arah | 70,8; hanya attention dua arah 71,4 | Tidak lebih baik dan lebih lambat |
| 28 | Encoder Korea sebagai guru | Encoder hanya unggul di WiC | Dihentikan sebelum latihan |
| 29 | Memilih ukuran model dan titik potong sebelum latihan | Lolos aturannya, tetapi aturan "bobot terbanyak, minimal separuh lapisan" tidak pernah kalah | Aturan sederhana sudah cukup |
| 30 | Aturan minimal separuh lapisan untuk semua model | Qwen3 yang dipotong separuh tetap setara tebakan | Tidak berlaku di keluarga lain |
| 31 | Model terpotong lebih cepat pada akurasi setara | Rasio waktu 0,59; 0,66; 0,95. Syaratnya 0,65 pada dua pasangan | Hanya satu pasangan yang memenuhi |
| 32 | Meramal titik potong dari lapisan tempat isi jawaban terbentuk | 5 dari 8 benar; syaratnya 7 | Ramalannya kurang tepat |
| 33 | Melatih huruf dan isi bersamaan | 0 dari 4 model naik; syaratnya 3 | Tidak menambah akurasi |

Tidak diuji karena sudah terbit: menggabungkan token per kata Korea, membuang token konteks menurut kedalaman,
penempatan LoRA pada model hibrida, dan melatih state awal.

## Pelajaran tambahan

1. **Cari aturan sederhana sebelum membuat pemilih.** Arah nomor 29 lolos ujinya sendiri, lalu disamai satu aturan satu baris.
2. **Ukur waktu dengan kernel cepat dan beberapa panjang teks.** Keuntungan waktu untuk satu soal pendek hampir hilang pada 300 token atau 16 soal sekaligus.
3. **Ramalan harus diuji pada kasus baru.** Arah nomor 32 cocok dengan 16 hasil lama, lalu gagal pada 8 hasil baru.
4. **Jangan menyimpulkan "tidak bisa" dari dua epoch.** Dengan enam epoch, huruf pada Qwen3-1.7B terpotong naik dari 40,3 ke 52,9.
5. **Komponen baru pada 0.8B selalu seri atau kalah** dari latihan biasa (nomor 24 sampai 27).
6. **Pakai token pembuka kalau modelnya punya.** EXAONE punya `[BOS]`, tetapi soal kita disusun tanpa token itu. Jawaban yang benar terbaca 54,0% tanpa token dan 65,8% dengan token (lapisan 16, belum dilatih). Pada latihan pengaruhnya 13,2 poin.
7. **Cari dulu apa yang sudah ditunjukkan preprint terdekat.** Preprint 2612.27951 sudah menunjukkan bahwa huruf membuat kerusakan model terpotong terlihat lebih parah. Klaim paper dipersempit ke perbaikannya.

## Antrean per 27 Desember 2026, 22.08 WIB

1. Uji penguat, 33 latihan: **selesai 28 Desember, 00.36**. Terbukti di dua keluarga Qwen: Qwen3.5-4B 44,9 ke 76,0 dan Qwen3-1.7B 40,5 ke 63,8. EXAONE 40,5 ke 50,6, tetapi satu putaran hanya +0,5, jadi klaim dibatasi ke Qwen.
2. Pemeriksaan EXAONE, 6 latihan (`configs/exaone_check.json`): **selesai 28 Desember, 01.37**. Token pembuka memang salah satu penyebab: cara isi naik dari 53,6 ke 66,8 (satu putaran, soal validasi). Diulang tiga putaran di soal uji tertutup: **lolos**, 48,4 ke 63,4.
3. Model utuh lawan terpotong, 12 latihan (`configs/depth_contrast.json`): **lolos 28 Desember, 07.20**. Cara isi menaikkan model terpotong 23 sampai 31 poin, tetapi menurunkan model utuh 1 sampai 2 poin.
4. Model Korea lain yang dipotong dan cara baca pembanding (`configs/extra_study.json`). HyperCLOVA X 12 dari 24 lapisan **lolos**: 40,5 ke 64,6 di ketiga putaran, jadi klaim boleh melampaui Qwen. Cara baca pembanding di dua model Qwen: isi 63,8 dan 76,0, menilai teks tiap pilihan 61,2 dan 71,2 dengan waktu 2 sampai 3 kali lebih lama. Kanana 16 dari 32 lapisan **lolos**: 40,6 ke 75,5.
5. Penerapan pada kategori yang tidak pernah dilatih: **dibatalkan 28 Desember, 09.55**, sebelum dijalankan. Fokus paper adalah metode, bukan penerapan.
6. Pilihan layer yang dibuang, 12 latihan (`configs/which_layers.json`): layer terakhir disimpan, dan 14 layer yang paling tidak berguna dibuang. **Selesai 28 Desember, 12.12**: huruf gagal di semua cara (39,5 sampai 40,5). Isi: 63,8 dengan 14 lapisan pertama, 56,9 kalau lapisan terakhir disimpan, 43,7 kalau dipilih menurut pengaruh. Klaim dibatasi ke model yang lapisan bawahnya tetap berurutan.
7. Pemeriksaan bagian dalam model, kenapa huruf gagal (`configs/why_letters.json`), selesai 28 Desember, 14.50: **3 dari 4 syarat terpenuhi**, jadi penjelasannya tetap ditulis sebagai tafsiran yang didukung bukti.

Nomor 2 sampai 5 hanya dijalankan kalau nomor 1 tidak gagal di kedua keluarga Qwen.

## Aturan yang berubah

- Boleh bukan arsitektur baru, asal belum ada jurnal yang melakukannya. Metodenya boleh umum untuk Jev; datanya bahasa Korea saja.
- Klaim boleh berupa akurasi lebih tinggi, atau akurasi setara yang lebih cepat. Biaya dan latency ikut dilaporkan, tanpa membaca dua kali.
- Semua model dilatih dua epoch.
- Risetnya dibuat sederhana: satu masalah, satu perbaikan, satu klaim.

## Data yang sudah pernah dibaca

- Bagian test KoBEST pernah dinilai sekali untuk 0.8B pada arah nomor 21. Tidak ada keputusan paper ini yang memakainya.
- 1.000 baris pertama KMMLU test sudah dipakai. Uji penguat memakai 2.000 baris sesudahnya.
