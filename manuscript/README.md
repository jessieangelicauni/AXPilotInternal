# Why Depth-Cut Decision Models Fail and How to Repair Them

Naskah aktif sejak 27 Desember 2026. Temuannya: model bahasa yang dipotong separuh lapisan atau lebih bisa gagal menjawab
dengan huruf A/B/C/D, tetapi tetap bisa belajar kalau yang dinilai isi pilihannya. Angka dan batasannya ada di
[RESULTS.md](../research/content_readout/RESULTS.md).

**Belum siap dikirim.** Tulisan `[Pending: ...]` menunggu uji penguat di [confirm_content.json](../configs/confirm_content.json).
Nama penulis dan afiliasi juga belum diisi.

Naskah lama tentang negasi dihentikan 24 Desember 2026 dan hanya ada di riwayat Git.

- Format: IEEEtran dua kolom, abstrak paling banyak 200 kata, lima keywords.
- `references.tex` dibuat dari `references.bib` dengan `python scripts/build_references.py`.
- `python scripts/check_manuscript.py` memeriksa format. Satu syarat belum terpenuhi: minimal lima artikel jurnal di daftar pustaka.
  Semua rujukan sekarang berasal dari prosiding konferensi, ditambah satu dataset.
- `main.pdf` dan `overleaf_upload.zip` harus dibangun ulang setelah sumbernya berubah.
