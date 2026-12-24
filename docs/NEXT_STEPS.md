# Langkah aktif: FFN and Sigmoid Attention Classifier

1. Ikuti [ATTENTION_CLASSIFIER.md](ATTENTION_CLASSIFIER.md) dan gunakan nama dalam
   [TERMINOLOGY.md](TERMINOLOGY.md).
2. Jalankan `python -m pytest tests/test_attention.py -q` dan
   `python examples/attention_synthetic.py`.
3. Pada laptop CUDA, jalankan contoh dengan `--pretrained --device cuda`.
   Ini pemeriksaan mekanisme/memori, bukan hasil benchmark.
4. Siapkan anotasi negasi, predikat, dan scope yang diperiksa penutur asli.
5. Tetapkan split berdasarkan sumber/konstruksi dan kontrol supervisi yang sama
   sebelum eksperimen. Gunakan data konfirmasi baru.
6. Periksa perbedaan mekanisme dari R-BSL, CL-GSAN, dan penelitian terdekat
   sebelum membuat klaim novelty.

## Catatan langkah studi empiris sebelumnya

# Langkah berikutnya: screening sebelum benchmark lengkap

## Keputusan terakhir

Fokus aktif adalah classifier kecil pada Qwen3-0.6B yang sepenuhnya dibekukan. Sebelum menghabiskan waktu untuk benchmark lengkap, lakukan screening untuk menilai kelayakan calon paper. Hasil screening tidak membuktikan novelty, generalisasi, atau penerimaan jurnal.

Laptop target: Lenovo LOQ Essential 15 dengan RTX 5050. GPU dan durasi studi belum diuji. Run CPU LoRA lama sudah dihentikan; jangan dijalankan kembali.

## Status implementasi saat ini

Mode screening khusus sudah diimplementasikan: scripts/run_screening.py, configs/screening.json, notebooks/Screening.ipynb. Runner hanya membuka train/selection dan tidak memanggil evaluator final atau temperature fitting. Panduan lengkap: SCREENING.md. Pengujian menggunakan data/bobot kecil; screening dataset asli di RTX5050 belum dijalankan.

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
- SCREENING.md: perintah runner/notebook screening dan batas interpretasi.
- VERIFICATION.md: hasil tes yang benar-benar dieksekusi; jangan menyamakan tes kode dengan hasil penelitian.

Catatan ini menyimpan keputusan dan status implementasi; screening data asli/GPU dan benchmark baru belum dijalankan.
