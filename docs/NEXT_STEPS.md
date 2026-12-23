# Langkah berikutnya: screening sebelum benchmark lengkap

## Keputusan terakhir

Fokus aktif adalah classifier kecil pada Qwen3-0.6B yang sepenuhnya dibekukan. Sebelum menghabiskan waktu untuk benchmark lengkap, lakukan screening untuk menilai kelayakan calon paper. Hasil screening tidak membuktikan novelty, generalisasi, atau penerimaan jurnal.

Laptop target: Lenovo LOQ Essential 15 dengan RTX 5050. GPU dan durasi studi belum diuji. Run CPU LoRA lama sudah dihentikan; jangan dijalankan kembali.

## Peringatan implementasi saat ini

**Mode screening khusus BELUM diimplementasikan.** Runner scripts/run_efficiency_study.py dan notebook Empirical_Efficiency.ipynb saat ini menjalankan protokol lengkap dan akhirnya mengevaluasi calibration/test. Jangan menjalankan sel benchmark penuh untuk screening.

Tugas kode berikutnya adalah membuat entry point screening yang hanya menerima train/selection, mempunyai folder hasil terpisah, dan berhenti sebelum membuka calibration/test. Mengubah fraksi atau seed dalam config runner penuh saja tidak memenuhi pembatasan ini.

## Persiapan di laptop lain

- [ ] Jalankan git pull origin main dari clone repositori.
- [ ] Ikuti NEW_LAPTOP.md untuk environment Python dan PyTorch CUDA.
- [ ] Pastikan CUDA dan operasi tensor GPU berhasil.
- [ ] Unduh bobot Qwen pinned dan siapkan SentiNeg/KLUE dari sumber resmi.
- [ ] Jangan menjalankan benchmark penuh sebelum mode screening tersedia.

## Protokol screening yang disepakati

| Komponen | Rencana |
|---|---|
| Backbone | Qwen asli, seluruh parameter beku, tanpa training LoRA |
| Task | SentiNeg dan KLUE-NLI, hasil terpisah |
| Head | Linear classifier dan ordinary adapter |
| Training fraction | 10% dan 100% dari prepared train |
| Seed | 42, 43, 44 |
| Subset | Grup utuh, bertingkat, sama antar-head pada seed yang sama |
| Data untuk evaluasi | Selection saja |
| Data yang tetap tertutup | Calibration dan test |
| Total kondisi | 2 task × 2 head × 2 fraksi × 3 seed = 24 fitting head |
| Metrik | Selection accuracy, NLL, variasi seed, waktu, dan memori |

Cache fitur bersama menghindari encoding backbone berulang pada setiap epoch. Selection tetap penuh. Persentase hanya merujuk data training, bukan seluruh biaya anotasi. Anggaran training, learning rate, dan early stopping ditetapkan dan dicatat sebelum screening; jangan mengubahnya terus-menerus untuk mengejar hasil selection yang menguntungkan.

## Pekerjaan implementasi berikutnya

- [ ] Buat runner/config screening dengan validasi train/selection saja.
- [ ] Pastikan runner tidak membaca file calibration/test atau memanggil evaluator final.
- [ ] Catat protokol, manifest subset, status, hasil selection, dan biaya pada folder screening terpisah.
- [ ] Pertahankan checkpoint/resume dan pengecekan cache/bobot beku.
- [ ] Tambahkan tes yang sengaja menggagalkan akses calibration/test untuk membuktikan keduanya tidak dibuka.
- [ ] Tambahkan ringkasan selection-only yang tidak dapat disalahartikan sebagai hasil test.
- [ ] Tambahkan notebook/sel screening dan tandai jelas perbedaan dengan benchmark lengkap.
- [ ] Jalankan screening di laptop GPU setelah implementasi diuji.

## Keputusan setelah screening

Nilai besar efek, arah yang konsisten antar-seed, kualitas probabilitas, dan biaya tambahan. Selisih kecil belum tentu tidak berguna jika penghematan biaya besar, tetapi tiga seed dan selection yang dipakai memilih checkpoint tidak menjadi bukti konfirmasi.

Jika sinyal cukup kuat, tetapkan protokol konfirmasi sebelum membuka calibration/test. Jika kontribusi lemah atau tidak konsisten, kita boleh membatalkan calon paper dan mencari ide lain dari analisis kesalahan train/selection. Simpan hasil pilot dan audit; tidak wajib menerbitkan setiap pilot, tetapi jangan menghilangkan pembanding yang relevan dari paper yang memakai eksperimen tersebut.

Sebelum implementasi mekanisme baru, periksa penelitian terdekat dan jelaskan perbedaannya. Classifier linear, adapter, dan frozen features sudah dikenal. Test yang telah dipakai mengembangkan ide tidak lagi menjadi konfirmasi independen untuk ide berikutnya.

## Berkas utama

- README.md: pintu masuk proyek.
- NEW_LAPTOP.md: persiapan laptop lain.
- EMPIRICAL_STUDY.md: protokol benchmark lengkap yang sudah diimplementasikan.
- FULL_DATA_RUN.md: cara menjalankan/resume benchmark lengkap, bukan screening.
- VERIFICATION.md: apa yang benar-benar sudah diuji; suite terakhir 109 passed.

Catatan ini menyimpan keputusan percakapan; tidak mengklaim screening atau benchmark baru sudah dijalankan.
