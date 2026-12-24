# Langkah aktif

**Melanjutkan di laptop lain:** ikuti [LANJUTKAN.md](LANJUTKAN.md).
Catatan diskusi dan tiga laporan: [discussion/README.md](discussion/README.md).

1. Arah aktif: negasi ganda Korea. Uji tanpa training lulus; lihat [DOUBLE_NEGATION.md](DOUBLE_NEGATION.md).
   Memori kata dan koherensi gagal; lihat [WORD_MEMORY.md](WORD_MEMORY.md) dan [COHERENCE_TEST.md](COHERENCE_TEST.md).
2. Head pembatal mengalahkan head biasa pada negasi ganda yang belum dilihat, tetapi melatih head biasa dengan negasi
   ganda masih lebih baik. Uji gabungan dengan jawaban "응/아니" gagal pada satu syarat di 0.8B. Berikutnya: uji dengan data
   training yang sama untuk semua head.
3. Di laptop, jalankan `python scripts/run_study.py speed`. Perintah ini mengukur waktu per langkah
   dan memori pada RTX 5050, lalu memproyeksikan jam seluruh studi terhadap batas 48 jam.
4. Pakai ulang runner, pembagian data, segel, dan perbandingan berpasangan di `study.py` untuk arah baru.
5. Naskah di `manuscript/` masih menjelaskan head negasi lama. Tulis ulang setelah suatu arah lulus uji awal.

Head negasi lama tetap tersedia: [ATTENTION_CLASSIFIER.md](ATTENTION_CLASSIFIER.md). Tandai seluruh kata negasi
saat menganotasi ("않았다", "없다", "아니다"), karena Qwen menggabungkan akar negasi dengan akhirannya.

## Catatan langkah studi empiris sebelumnya

# Langkah berikutnya: screening sebelum benchmark lengkap

## Keputusan terakhir

Fokus aktif adalah classifier kecil pada Qwen3-0.6B yang sepenuhnya dibekukan. Sebelum menghabiskan waktu untuk benchmark lengkap, lakukan screening untuk menilai kelayakan calon paper. Hasil screening tidak membuktikan novelty, generalisasi, atau penerimaan jurnal.

Laptop target: Lenovo LOQ Essential 15 dengan RTX 5050. GPU dan durasi studi belum diuji. Run CPU LoRA lama sudah dihentikan; jangan dijalankan kembali.

## Status implementasi saat ini

Mode screening khusus sudah diimplementasikan: scripts/run_screening.py, configs/screening.json, notebooks/Screening.ipynb. Runner hanya membuka train/selection dan tidak memanggil evaluator final atau temperature fitting. Panduan lengkap: SCREENING.md. Screening GPU sudah selesai dan dirangkum di Q1_RESEARCH_ASSESSMENT.md bagian 1.

Runner scripts/run_efficiency_study.py dan notebook Empirical_Efficiency.ipynb tetap benchmark final terpisah. Jangan menjalankannya untuk screening.

## Persiapan di laptop lain

- [ ] Jalankan git pull origin main dari clone repositori.
- [ ] Ikuti NEW_LAPTOP.md untuk environment Python dan PyTorch CUDA.
- [ ] Pastikan CUDA dan operasi tensor GPU berhasil.
- [ ] Unduh bobot Qwen pinned dan siapkan SentiNeg/KLUE dari sumber resmi.
- [ ] Jalankan notebooks/Screening.ipynb atau scripts/run_screening.py; jangan mulai benchmark final dahulu.

## Protokol screening yang disepakati

| Komponen | Rencana |
|---|---|
| Backbone | Qwen asli, seluruh parameter beku, tanpa training LoRA |
| Task | SentiNeg dan KLUE-NLI, hasil terpisah |
| Head | Classifier linear |
| Training fraction | 10% dan 100% dari prepared train |
| Seed | 42, 43, 44 |
| Subset | Grup utuh, bertingkat, sama antar-head pada seed yang sama |
| Data untuk evaluasi | Selection saja |
| Data yang tetap tertutup | Calibration dan test |
| Total kondisi | 2 task × 2 fraksi × 3 seed = 12 fitting head |
| Metrik | Selection accuracy, NLL, variasi seed, waktu, dan memori |

Cache fitur bersama menghindari encoding backbone berulang pada setiap epoch. Selection tetap penuh. Persentase hanya merujuk data training, bukan seluruh biaya anotasi. Anggaran training, learning rate, dan early stopping ditetapkan dan dicatat sebelum screening; jangan mengubahnya terus-menerus untuk mengejar hasil selection yang menguntungkan.

## Implementasi dan tugas yang tersisa

- [x] Buat runner/config screening dengan validasi train/selection saja.
- [x] Pastikan runner tidak membaca file calibration/test atau memanggil evaluator final.
- [x] Catat protokol, manifest subset, status, hasil selection, dan biaya pada folder screening terpisah.
- [x] Pertahankan checkpoint/resume dan pengecekan cache/bobot beku.
- [x] Tambahkan tes yang sengaja menggagalkan akses calibration/test untuk membuktikan keduanya tidak dibuka.
- [x] Tambahkan ringkasan selection-only yang tidak dapat disalahartikan sebagai hasil test.
- [x] Tambahkan notebook/sel screening dan tandai jelas perbedaan dengan benchmark lengkap.
- [x] Jalankan screening di laptop GPU setelah implementasi diuji.

## Keputusan setelah screening

Nilai besar efek, arah yang konsisten antar-seed, kualitas probabilitas, dan biaya tambahan. Selisih kecil belum tentu tidak berguna jika penghematan biaya besar, tetapi tiga seed dan selection yang dipakai memilih checkpoint tidak menjadi bukti konfirmasi.

Jika sinyal cukup kuat, tetapkan protokol konfirmasi sebelum membuka calibration/test. Jika kontribusi lemah atau tidak konsisten, kita boleh membatalkan calon paper dan mencari ide lain dari analisis kesalahan train/selection. Simpan hasil pilot dan audit; tidak wajib menerbitkan setiap pilot, tetapi jangan menghilangkan pembanding yang relevan dari paper yang memakai eksperimen tersebut.

Sebelum implementasi mekanisme baru, periksa penelitian terdekat dan jelaskan perbedaannya. Classifier linear, adapter, dan frozen features sudah dikenal. Test yang telah dipakai mengembangkan ide tidak lagi menjadi konfirmasi independen untuk ide berikutnya.

## Berkas utama

- README.md: pintu masuk proyek.
- NEW_LAPTOP.md: persiapan laptop lain.
- EMPIRICAL_STUDY.md: protokol benchmark lengkap yang sudah diimplementasikan.
- FULL_DATA_RUN.md: cara menjalankan/resume benchmark lengkap, bukan screening.
- SCREENING.md: perintah runner/notebook screening dan batas interpretasi.
- VERIFICATION.md: hasil tes yang benar-benar dieksekusi; jangan menyamakan tes kode dengan hasil penelitian.

Catatan ini menyimpan keputusan dan status implementasi; screening GPU sudah selesai (lihat Q1_RESEARCH_ASSESSMENT.md), benchmark baru belum dijalankan.
