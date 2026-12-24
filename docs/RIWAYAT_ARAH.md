# Riwayat arah riset: apa yang sudah dicoba dan kenapa berhenti

**Status 24 Desember 2026, 22:45 WIB: belum ada arsitektur yang lolos.** Baca halaman ini sebelum mengusulkan ide baru.
Semua angka di bawah berasal dari uji yang benar-benar dijalankan. Sebagian besar ujinya kecil, jadi angkanya untuk menyaring ide, bukan bukti paper.

## Pelajaran: periksa ini sebelum menguji ide baru

1. **Bandingkan dengan head biasa yang disetel adil.** Pada data yang mirip data latih, head biasa menyamai atau mengalahkan semua layer baru.
   Keunggulan 15 poin pada hubungan antarpembicara hilang setelah head biasa disetel.
2. **Bandingkan dengan aturan sederhana.** Tabel empat baris, hitungan akhiran sopan, dan koreksi ejaan mengalahkan atau menyamai model yang dilatih.
3. **Uji pada data publik asli sejak awal.** Layer negasi mendapat 96,5% pada dialog buatan skrip, tetapi hanya 38% pada tanya jawab asli.
4. **Cek apakah tambahan contoh sudah cukup.** Sekitar 128 contoh negasi ganda membuat head biasa menyusul.
5. **Cek model yang lebih besar.** Masalah Hanja hampir hilang pada model 4B.
6. **Cek rumusnya, bukan hanya namanya.** Layer negasi ternyata kasus khusus QuasiNet, dan versi yang bergantung pada bentuk negasi adalah layer yang sama.
7. **Ulangi pada data baru sebelum menyimpulkan.** Koreksi probabilitas unggul jelas pada data pertama, lalu gagal pada 1.000 soal baru.
8. **Pastikan kasus biasa tidak rusak.** Layer negasi kehilangan 3,5 sampai 5,8 poin pada bentuk yang sudah dilatih; batasnya 2 poin.
9. **Periksa cacat dataset.** Pada KOCOH, konteks saja sudah menebak komentar yang benar pada 92% pasangan.
10. **Tulis aturan lulus sebelum uji, lalu patuhi.** Kalau gagal, berhenti. Jangan melonggarkan batas.

## Aturan proyek yang berlaku

- Tujuan: arsitektur saraf baru yang terinspirasi Jev (keputusan sekali baca) dan dirancang untuk bahasa Korea, untuk jurnal Scopus Q1.
- Masalah harus berasal dari limitation atau future work yang tertulis di paper terindeks Scopus sebelumnya.
- Masalahnya harus cocok untuk Jev: jawabannya pilihan, ya/tidak, atau skor dalam satu kali baca.
- Fokus pada bahasa Korea, NLP, dan Jev. Masalah sosial atau pemerintahan Korea di luar cakupan.
- Semua data harus dataset publik, untuk training maupun uji. Tidak ada kalimat buatan sendiri.
- Label hanya dari dataset publik; studi tidak memakai anotasi atau pemeriksaan oleh manusia.
- Sumber: 2021 sampai Desember 2026, terindeks Scopus. Tanpa arXiv, MDPI, atau jurnal predator; preprint hanya untuk cek kebaruan.
- Seluruh studi muat di RTX 5050 (8 GB) dengan training di bawah dua hari dan disk terbatas. Tanpa API komersial.
- Kalau hasil awal tidak sesuai aturan yang ditulis, langsung ganti ide.

## Semua arah yang diuji hari ini

| No. | Arah | Hasil utama | Kenapa berhenti |
|---|---|---|---|
| 1 | Memori per kata, bukan per token | Memulihkan peluruhan asli hanya mengurangi perubahan jawaban 4,3%; syaratnya 20% | Penyebab yang diduga ternyata kecil |
| 2 | Koherensi antarpertanyaan | 0.8B gagal di ketiga aturan; log loss +0,0065 terhadap satu pertanyaan. 2B tidak selesai | Tidak lebih baik daripada bertanya sekali |
| 3 | Layer pembalik untuk negasi ganda | Tanpa contoh negasi ganda 84% / 82% lawan 42% / 40%; head biasa yang diberi contoh 96% / 95% (0.8B / 2B) | Merusak bentuk yang sudah dilatih; rumusnya tidak baru |
| 4 | Negasi ganda diperluas ke 응/아니 | Dialog skrip 96,5% lawan 50%. Pada 356 jawaban asli: layer 38%, head biasa 44%, aturan sederhana 84% | Keunggulannya hanya ada pada dialog buatan |
| 5 | Efek negasi menurut bentuk dan giliran bicara | Tidak dilatih | Secara matematis sama dengan layer nomor 3 |
| 6 | Arti 예/아니 di risalah Majelis Nasional | Tabel empat baris 84%, head kecil 77% sampai 82%. Model 4B 29% pada 안 + 아니 (sekitar 20 kasus) | Paper data dan temuan, bukan arsitektur; tidak dipilih |
| 7 | Membaca hanya token akhir setiap kata | Kesesuaian dengan model penuh 87%; membuang token secara acak 90% | Tidak lebih baik daripada acak |
| 8 | Kata dengan Hanja berbeda | 4B benar 23 dari 26, 2B 48 dari 61 | Mengecil pada model besar; HanjaBridge (AAAI) sudah dekat |
| 9 | Salah ketik huruf Korea | 2B turun dari 88% ke 71%; daftar kata dan model kecil di luar jaringan mengembalikannya ke 88% (68 soal) | Tidak perlu layer baru |
| 10 | Siapa atasan dalam percakapan | Layer 68,7% lawan 69,0%; dengan 32 sampai 128 contoh 59,7% lawan 65,9% | Kalah dari head biasa ditambah hitungan akhiran sopan |
| 11 | Komentar yang bergantung pada konteks | Layer 70,7%, head biasa 75,5% | Kalah dari head biasa; dataset punya cacat |
| 12 | Membaca probabilitas dari semua lapisan | Kesalahan kalibrasi 0,163; koreksi suhu biasa 0,161 | Mekanisme barunya tidak menambah apa pun |
| 13 | Koreksi probabilitas dari pasangan soal Inggris dan Korea | Data pertama 0,042. Pada 1.000 soal baru 0,062 lawan 0,085; selisih log loss 0,026, syaratnya 0,03 | Keunggulan terlalu kecil dan belum pasti |
| 14 | Mengoreksi memori Gated DeltaNet setelah membaca | Perbaikan log loss paling besar 0,000; memori Inggris penuh memberi 0,082 | Koreksi tidak memulihkan apa pun |
| 15 | Membaca ulang dengan memori dari bacaan pertama | Perubahan pada bahasa Korea -0,012, interval -0,043 sampai 0,019 | Tidak ada perbaikan yang pasti |
| 16 | Satu vektor per kata Korea setelah lapisan 4 atau 8 | Akurasi turun 7,0 sampai 7,5 poin (batas 2); tidak pasti lebih baik daripada blok berukuran sama (186 soal) | Batas kata tidak menambah apa pun; versi yang dilatih belum diuji |
| 17 | Bobot 4-bit lebih merusak bahasa Korea | Jawaban berubah 54% dalam bahasa Korea dan 60% dalam bahasa Inggris (280 soal) | Tidak benar pada 4-bit; 3-bit tidak selesai dan sudah dibahas di preprint |

Rincian: [memori kata](WORD_MEMORY.md) · [koherensi](COHERENCE_TEST.md) · [negasi ganda dan 응/아니](DOUBLE_NEGATION.md) ·
[uji nomor 6 sampai 15](discussion/1-literature-review.md) · nomor 16 dan 17 hanya di folder skrip · [skrip, aturan, dan angka](../research/direction_tests/README.md).

Arah sebelum hari ini (adapter, transfer kalibrasi, gaya premis, penghapusan premis) ada di [Q1_RESEARCH_ASSESSMENT.md](Q1_RESEARCH_ASSESSMENT.md).

### Yang sudah diketahui tentang selisih bahasa Korea dan Inggris

Pada 1.002 soal yang sama, Qwen3.5-2B benar 58% dalam bahasa Inggris dan 43% dalam bahasa Korea. Mengganti memori Gated DeltaNet
Korea dengan memori dari soal Inggris yang sama memulihkan sekitar separuh selisihnya, dengan interval sedikit di atas nol.
Mengganti memori attention memberi hasil yang sama besar, jadi memori Gated DeltaNet bukan penyebab utama.

## Ide yang ditolak tanpa uji

- **Sudah ada di literatur:** head yang tidak peduli urutan opsi, head yang tahan opsi kembar, opsi menahan jawaban, bentuk head baru,
  suntikan jamo, pemilihan lapisan per bahasa, dan fine-tuning Korea 4B.
- **Keputusan sebelum kata kerja akhir:** metodenya sudah terbit di NeurIPS 2025.
- **Urutan kata bebas:** sudah diteliti untuk bahasa Korea di COLM 2024.
- **Satuan angka 만 dan 억:** pengubah angka sederhana sudah cukup.
- **Komite untuk rancangan undang-undang:** di luar cakupan bahasa.
- **State awal yang dilatih atau pergeseran state tetap:** sudah ada di preprint. Peta linear setelah membaca setara dengan LoRA pada proyeksi query dan output.
- **Penggabungan opsi di memori recurrent:** pada uji mainan hasilnya sama dengan blok attention di akhir (gaya Jeva). [Analisis kode](discussion/2-code-analysis.md)

## Yang belum pernah diuji

- Apakah LoRA biasa sudah mengecilkan selisih Korea dan Inggris. Pembanding ini wajib untuk ide yang mengubah bagian dalam model.
  Pengukurannya sedang berjalan di RTX 5050; hasilnya belum ada.
- Perubahan di dalam model yang benar-benar dilatih. Semua uji sejauh ini memakai model beku.
- Calon ide cadangan dari analisis kode: partikel kasus yang mengatur cara frasa disimpan di memori.

Arah berikutnya sedang dicari lebih luas di arsitektur Jev, misalnya memori, komputasi bersyarat, keluar lebih awal, perbandingan opsi,
menahan jawaban, dan tujuan training.

## Data yang sudah pernah dibaca

Data ini tidak bisa lagi menjadi test akhir yang bersih:

- Semua 397 contoh test SentiNeg, 750 dari 1.000 premis test KLUE-NLI, 750 premis test KorNLI, dan test LEAP-NLI.
- Sedikitnya 2.000 soal MMMLU Korea, ditambah soal untuk uji memori. Periksa seed di `probability_readout` dan `inside_model`.
- 412 dialog SCRIPTS, 600 contoh KOCOH, dan 68 contoh KoBEST COPA.
- 300 kata kerja di `configs/final_verbs.json` belum dibuka, tetapi kalimatnya buatan skrip sehingga tidak sesuai aturan data sekarang.

**Jangan dipakai:** kumpulan percakapan multi-sesi di Hugging Face yang tampaknya berasal dari AI Hub. Datanya tidak boleh dibagikan ulang.

## Naskah

Naskah di `manuscript/` membahas layer negasi yang sudah dihentikan. Jangan dikirim ke jurnal.
