# Screening train/selection

## Tujuan dan batas

Screening menilai apakah perbandingan head layak dikembangkan menjadi calon paper. Hasilnya bukan konfirmasi independen, bukti novelty, atau jaminan jurnal. Hanya train dan selection yang dibuka runner. Tidak ada temperature fitting, calibration/test evaluation, atau automatic promotion ke benchmark final.

Default: Qwen3-0.6B asli beku; linear versus ordinary adapter; fraksi training nominal 10% dan 100%; seed 42,43,44; SentiNeg dan KLUE-NLI terpisah. Total 24 fitting head, bukan 24 training backbone. Original backbone tidak memperoleh gradien. Linear mulai dari salinan readout yang sama pada setiap seed; adapter juga memiliki variasi inisialisasi. Subset dan urutan batch mengikuti seed, sama antar-metode.

Konfigurasi configs/screening.json menetapkan learning rate tunggal 0.001, cap 10 epoch, patience tiga berdasarkan selection NLL, batch delapan, FP32. Ini screening satu konfigurasi optimizer, bukan pencarian optimal lengkap. Tidak ada tuning otomatis untuk mengejar pola selection.

## Menjalankan di laptop GPU

Ikuti NEW_LAPTOP.md untuk environment, bobot resmi, dan data. Kemudian:

    python scripts/run_screening.py --run-dir runs/screening_gpu --device cuda --threads 4
    python scripts/screening_status.py --run-dir runs/screening_gpu
    python scripts/summarize_screening.py --run-dir runs/screening_gpu

Notebook yang sesuai: notebooks/Screening.ipynb. Jangan memakai Empirical_Efficiency.ipynb untuk screening; notebook itu adalah benchmark lengkap.

Untuk CPU, pilih --device cpu dan folder runs/screening_cpu. Tidak ada fallback CUDA ke CPU. Durasi dan fit RTX5050 belum diuji. Perubahan implementasi ini tidak otomatis menjalankan screening data asli.

Persiapan dataset dapat membaca sumber resmi dan seluruh split untuk membuat partisi serta menghindari origin leakage; itu bukan evaluasi model. Runner screening sendiri tidak membuka prepared calibration.jsonl/test.jsonl, tidak membuat final_cache, dan tidak memakai evaluator final. Mengubah config benchmark lengkap menjadi dua fraksi saja tidak memberi jaminan yang sama.

## Checkpoint dan biaya

Folder output terpisah memiliki protocol.json, status.json, fit_cache, manifest subset, checkpoint best/last/partial, sessions, dan selection_report.json. Cache final-vector diperiksa asal/checksum-nya. Trial selesai dilewati saat rerun. Resume mempertahankan optimizer/RNG/urutan data dan menolak data/config/cache berbeda.

Ulangi perintah sama setelah berhenti tertib. Bila proses mati paksa, --recover-stale-lock hanya dipakai setelah PID lama tidak hidup. Tidak boleh ada dua proses pada folder yang sama. Recovery lock membutuhkan psutil yang tercantum sebagai dependency proyek.

Cache mempunyai ledger wall time yang mencakup pemanggilan cache penuh, termasuk pemeriksaan/penulisan yang selesai. Biaya encoding dibagi bersama seluruh head; cold-start satu konfigurasi harus membawa biaya cache penuh. Sesi yang mati paksa dapat memiliki clock yang belum tertutup dan tidak boleh dianggap nol biaya. GPU peaks memakai allocator PyTorch; CPU peak adalah lifetime proses, bukan peak fase yang terisolasi. Cached selection time bukan latency deployment pada teks baru.

## Hasil selection

- SELECTION_SUMMARY.csv dan SELECTION_SUMMARY.md: mean/SD selection accuracy, macro-F1, raw NLL/Brier/ECE, parameter, dan waktu head.
- SELECTION_PAIRED_DIFFERENCES.json: adapter minus linear per seed dan jumlah seed positif/tie/negatif.
- SCREENING_COSTS.json: biaya cache dan sesi head dengan batas pencatatan.
- selection_report.json per trial: prediksi yang dapat diaudit, checkpoint identity, serta penanda selection-only.

Selection memilih checkpoint, sehingga kualitas dan confidence metrics pada split ini bisa optimistis. Tidak ada fitting temperature pada selection. Tidak ada p-value atau confidence interval dari tiga seed. SD juga mencampur variasi subset dan urutan training; linear mempunyai inisialisasi readout tetap. Selection tetap penuh; 10% hanya fraksi training, bukan seluruh anggaran label.

## Keputusan selanjutnya

Nilai besar efek, konsistensi, probabilitas, dan biaya. Selisih kecil dapat berarti jika manfaat biayanya besar. Sinyal lemah pada satu learning rate bukan bukti bahwa suatu keluarga metode selalu buruk. Jika kontribusi tidak cukup, simpan audit, batalkan calon paper bila perlu, dan cari masalah lebih spesifik dari train/selection. Periksa related work sebelum membangun mekanisme baru.

Calibration/test tetap disimpan untuk protokol konfirmasi yang dibekukan kemudian. Mode screening tidak dapat menyatakan hasil akhir atau mengaktifkan evaluasi test. Pengujian implementasi dengan data kecil bukan hasil screening data asli.
