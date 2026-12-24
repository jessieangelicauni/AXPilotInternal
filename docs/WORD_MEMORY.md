# Memori kata: mekanisme dan uji penghentian

Status: **dihentikan pada 24 Desember 2026** oleh aturan yang ditetapkan sebelum hasil dibaca.

## Gagasan

Layer Gated DeltaNet pada Qwen3.5 memperbarui memori S untuk setiap token t:

    S <- exp(g_t) S            peluruhan, g_t <= 0
    S <- S + beta_t k_t (v_t - S^T k_t)^T

Kata yang sama menerima lebih banyak peluruhan dan tulisan bila dipecah menjadi lebih banyak token.
Memori kata memberi anggaran per kata w dengan n token dan u karakter:

    G_w = r(u) * mean_t g_t               dibayar seluruhnya di token pertama
    K_w = r(u) * mean_t log(1 - beta_t)   dibagi rata: beta' = 1 - exp(K_w / n)
    r(u) = exp(a + b log u)               a dan b dilatih per head

`r` hanya membaca teks, jadi pemisahan token tidak dapat mengubahnya.

**Sifat yang diuji.** Bila token-token satu kata membawa k, v, g, dan beta yang sama, n tulisan memberi state yang
sama dengan satu tulisan. Alasannya: tiap tulisan mengalikan komponen S pada k dengan (1 - beta'), dan hasil kali
n faktor itu adalah exp(K_w). Sifat ini tidak berlaku bila hanya peluruhan yang diubah. Pada teks nyata, k dan v
berbeda antarpotongan, sehingga kesamaannya hanya mendekati. Tes: `tests/test_words.py`.

Mode ini memerlukan seluruh kata sekaligus. Ia cocok untuk keputusan sekali baca, bukan generasi token demi token.

## Uji tanpa training

Aturan ada di `configs/split_test.json` dan di-commit sebelum contoh dinilai. Sebelum satu hasil pun dibaca, run
dimulai ulang dari nol dengan BF16, presisi asli checkpoint, agar lebih cepat. Data hanya baris train resmi.
Runner dicoba lebih dulu pada 3 contoh per task dengan seed lain; hasil percobaan itu terlihat, tetapi aturannya sudah
tertulis dan tidak diubah. Kepekaan adalah Jensen-Shannon divergence antara jawaban pada token asli dan token yang dipecah ulang.

| Besaran | Nilai | Interval 95% |
|---|---:|---:|
| Kepekaan Qwen3.5-0.8B (hybrid) | 0,00268 | 0,00222 sampai 0,00318 |
| Kepekaan Qwen3-0.6B (attention saja) | 0,00266 | 0,00214 sampai 0,00322 |
| Rasio | 1,01 | 0,79 sampai 1,29 |
| Pengurangan bila peluruhan asli dipulihkan | 4,3% | 2,8% sampai 5,8% |
| Pengurangan bila peluruhan dan penulisan dipulihkan | 1,1% | -2,5% sampai 4,6% |
| Pengurangan bila koreksi dipasang pada kata yang salah | -24,1% | -30,7% sampai -18,6% |

## Cara membaca hasil

- Bukti terkuat berasal dari dalam satu model: memulihkan total peluruhan asli setiap kata hampir tidak mengubah
  kepekaan. Batas atas 5,8% jauh di bawah syarat 20%.
- Perbandingan antarmodel lemah. Akurasi zero-shot rendah pada banyak task, dan temperature besar meratakan jawaban
  model attention. Pemeriksaan tambahan yang tidak ditetapkan sebelumnya memberi arah berbeda: tanpa temperature,
  rasionya 0,38; pergeseran logit relatif lebih besar pada hybrid di tiga dari lima task.
- Tokenizer kedua model berbeda. Rata-rata 8,0 token ditambahkan pada hybrid dan 4,7 pada model attention.
- Model belum dilatih untuk task ini. Uji ini tidak membuktikan hasil yang sama setelah training.

## Mengulang uji

    python scripts/run_split_test.py --device cuda

Runner menulis satu baris per contoh dan melanjutkan run yang terputus.
