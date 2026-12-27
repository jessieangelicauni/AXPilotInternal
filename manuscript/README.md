> **Naskah di folder ini sudah tidak berlaku.** Isinya ide lama tentang negasi, yang dihentikan 24 Desember 2026. Jangan dikirim ke jurnal.
> Arah riset sekarang: [RIWAYAT_ARAH_2.md](../docs/RIWAYAT_ARAH_2.md).

# FFN and Sigmoid Attention Classifier

Naskah aktif menjelaskan Frozen Qwen Backbone, Bottleneck FFN, Negation Token
Classifier, Predicate Token Classifier, Sigmoid Attention, Attention-based
Residual Update, Attention Pooling, dan Classification Head.

Nama mengikuti [TERMINOLOGY.md](../docs/TERMINOLOGY.md). Metode sesuai kode
`attention_head.py` dan `attention_model.py`. Naskah tidak mengklaim novelty
terbukti, peningkatan akurasi, kalibrasi yang sudah diukur, atau fit GPU 8 GB.

Format: IEEEtran journal dua kolom, label Keywords, abstrak maksimum 200 kata,
lima keywords, Introduction tanpa subbagian, serta tiga paragraf kontribusi.
Results and Discussion dan Conclusion masih pending.

`references.tex` dibuat dari `references.bib` dengan
`python scripts/build_references.py`. Periksa dengan
`python scripts/check_manuscript.py`. Pemeriksaan statis bukan kompilasi PDF.

`main.pdf` telah dibangun ulang dengan Tectonic dan diperiksa tampilannya.
`overleaf_upload.zip` dibangun ulang dari sumber terbaru beserta istilah resmi.
Bangun ulang kedua keluaran setelah sumber berubah.
Paket Overleaf memakai `main.tex` sebagai dokumen utama. Naskah studi empiris
sebelumnya tetap dapat dilihat melalui riwayat Git sebelum pembaruan ini.
