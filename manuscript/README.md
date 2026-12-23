# IEEE two-column manuscript

main.tex memakai IEEEtran journal two-column, Introduction tanpa subbagian, Keywords, dan tiga paragraf kontribusi bernomor. Abstract maksimal 200 kata dan lima keywords.

Daftar referensi aktif ada di references.tex dan dimasukkan langsung oleh main.tex. Ini menghindari kebutuhan menjalankan BibTeX untuk menampilkan sitasi. references.bib menyimpan metadata; perbarui lalu jalankan python scripts/build_references.py dari root proyek untuk menyelaraskan keduanya.

Untuk publikasi yang judulnya memuat istilah teknis lama, rujukan menggunakan penulis, venue, tahun, halaman, serta tautan sumber tanpa mengganti judul dengan judul buatan.

Upload seluruh isi overleaf_upload.zip, lalu pilih main.tex sebagai dokumen utama dan Recompile. Dengan pdflatex lokal, jalankan pdflatex main dua kali dari folder manuscript. Tectonic menjalankan pengulangan yang diperlukan secara otomatis.

Hasil benchmark tetap pending. Format dan sitasi tidak membuktikan hasil penelitian atau menjamin penerimaan jurnal.
