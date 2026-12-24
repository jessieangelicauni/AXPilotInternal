# Naskah: head hasil kali tanda untuk negasi Korea

**Status: dihentikan.** Layer ini gagal pada aturannya sebelum uji akhir, jadi naskah ini belum boleh dikirim.

Naskah menjelaskan `GatedHead` di `src/korean_decision/gated_head.py` dan uji A sampai E di
`scripts/run_composition_test.py`. Angka di Tabel III dan IV berasal dari uji yang aturannya di-commit lebih dahulu:
[DOUBLE_NEGATION.md](../docs/DOUBLE_NEGATION.md). Hasil uji akhir masih ditandai Pending dan hanya boleh diisi dari run
yang benar-benar selesai.

Naskah tidak mengklaim operator baru, karena QuasiNet sudah memuat rumus yang sama. Preprint itu disebut di catatan kaki;
`references.bib` tetap tanpa arXiv dan MDPI.

Format: IEEEtran journal dua kolom, abstrak maksimum 200 kata, lima keywords. Bangun ulang setelah sumber berubah:

    python scripts/build_references.py
    python scripts/check_manuscript.py
    cd manuscript && pdflatex main.tex && pdflatex main.tex

`overleaf_upload.zip` memuat `main.tex`, `references.tex`, dan `references.bib`.
