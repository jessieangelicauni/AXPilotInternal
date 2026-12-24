# Uji koherensi antarpertanyaan

Status: **belum selesai, dihentikan atas permintaan pada 24 Desember 2026.** Qwen3.5-0.8B lengkap (1.200 contoh).
Qwen3.5-2B baru 531 dari 1.200 contoh, dan hasil parsialnya belum dinilai.

Uji ini menanyakan satu soal beserta pertanyaan yang terkait secara logis, lalu memproyeksikan jawabannya ke
distribusi yang konsisten. Pembandingnya adalah parafrase dengan jumlah pertanyaan yang sama. Relasi ditulis tangan.
Aturan ada di `configs/coherence_test.json` dan di-commit (0f3c559) sebelum contoh dinilai.

## Hasil Qwen3.5-0.8B

Selisih log loss; nilai negatif berarti proyeksi lebih baik.

| Perbandingan | Selisih | Interval 95% | Syarat |
|---|---:|---:|---|
| Proyeksi dikurangi pertanyaan tunggal | +0,0065 | -0,0026 sampai 0,0160 | paling banyak -0,01 dan interval di bawah 0 |
| Proyeksi dikurangi parafrase | +0,0023 | -0,0097 sampai 0,0140 | di bawah 0 |
| Proyeksi dikurangi relasi yang salah | +0,0002 | -0,0157 sampai 0,0163 | interval di bawah 0 |

Aturan harus terpenuhi pada **setiap** model. Karena model kecil gagal, keputusan menurut aturan sudah pasti: arah ini
tidak lulus. Menyelesaikan model 2B tetap berguna untuk melihat apakah kegagalan berasal dari model yang terlalu lemah:
pada BoolQ, WiC, dan COPA, model kecil hampir tidak lebih baik daripada menebak frekuensi label.

## Penelitian terdekat

- Proyeksi dengan relasi yang diberikan sudah ada pada [arXiv 2605.30335](https://arxiv.org/abs/2605.30335) (preprint).
- [LoCo-LMs](https://arxiv.org/abs/2409.13724) melatih konsistensi logis melalui semantic loss.

Yang tersisa untuk diklaim hanya relasi yang dipelajari di dalam satu forward pass.
