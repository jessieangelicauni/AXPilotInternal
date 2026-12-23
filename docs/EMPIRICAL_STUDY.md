# Studi efisiensi empiris keputusan bahasa Korea

## Pertanyaan utama

Berapa biaya yang diperlukan classifier kecil pada Qwen3-0.6B asli yang dibekukan untuk mencapai kualitas keputusan Korea yang sebanding dengan LoRA? Tujuan penelitian adalah mengukur trade-off kualitas dan biaya, bukan memperkenalkan arsitektur baru.

## Jalur yang dibandingkan

| Jalur | Sumber fitur | Parameter yang dilatih | Peran |
|---|---|---|---|
| Original readout | Qwen asli, tanpa LoRA | Tidak ada | Titik awal |
| Linear classifier | Qwen asli, tanpa LoRA | Linear hidden-to-label dan bias | Pembanding sederhana wajib |
| Ordinary adapter | Qwen asli, tanpa LoRA | Residual MLP, readout tetap | Pembanding adaptasi representasi |
| LoReFT operator control | Qwen asli, tanpa LoRA | Operator rank kecil, readout tetap | Pembanding metode terdahulu |
| LoRA | Qwen asli pada awal training | LoRA query/value, readout tetap | Pembanding adaptasi backbone |

Linear classifier dimulai dengan salinan label embedding Qwen dan bias nol supaya semua jalur memiliki skor awal yang sama. Ini pilihan protokol, bukan mekanisme baru. Jumlah parameter classifier bergantung pada jumlah label, sehingga ia tidak dianggap parameter-matched dengan adapter. Adapter dan kontrol LoReFT memakai rank 16; LoRA rank 8. Seluruh jumlah parameter dilaporkan, tidak disembunyikan melalui satu istilah 'lightweight'.

Eksperimen lama dengan LoRA terlatih yang dibekukan hanya analisis tambahan. Biaya fitting LoRA sebelumnya wajib dibawa bila jalur itu dibandingkan. Future/past/local gate menjadi diagnostik eksploratif terdahulu, bukan primary hypothesis baru. Skor lama tidak dibandingkan langsung dengan konfigurasi baru yang berbeda anggaran.

## Data dan pemilihan model

Gunakan seluruh partisi train origin-clean SentiNeg untuk eksperimen utama; KLUE-NLI adalah replikasi lintas tugas dengan label berbeda. Thunder yang masih memerlukan akses tidak menjadi prasyarat studi inti. Tidak menggabungkan label sentiment dan NLI. Catat semua data yang dikeluarkan untuk mencegah origin leakage. Dokumen DATASETS.md memuat sumber dan pembagian.

Train melatih parameter; selection memilih checkpoint dan hyperparameter; calibration hanya memasang temperature; test hanya menilai konfigurasi final. Lima seed cocok 42–46. Pada jalur Qwen beku, seed mengubah head dan urutan batch, bukan backbone. Pada LoRA, setiap seed melatih LoRA baru. Jangan menyebut kedua variasi ini sebagai sumber variansi yang identik.

Linear/adapter/LoReFT dan LoRA mendapat jumlah percobaan hyperparameter yang sama: tiga learning rate per metode (head: 0.0001, 0.0003, 0.001; LoRA: 0.00003, 0.0001, 0.0003) pada seed 42, batas 10 epoch, patience 3 berdasarkan selection NLL. Pilih konfigurasi dengan NLL terendah lalu bekukan untuk seed 43–46; laporkan bahwa seed 42 juga dipakai untuk tuning dan berikan ringkasan empat seed sisanya. Rank tidak dituning pada test. Jadwal learning rate konstan, AdamW, effective batch delapan, clipping satu; rincian precision dicatat per fase. Ini anggaran tuning sama, bukan waktu atau jumlah parameter sama. Semua percobaan gagal/OOM tetap dihitung.

## Kriteria utama dan statistik

Bandingkan ordinary adapter beku terhadap LoRA pada SentiNeg. Laporkan selisih akurasi dan interval resampling pasangan seed/grup, NLL, Brier, ECE, serta seluruh biaya. Sebagai target praktis yang ditetapkan sebelum test, toleransi penurunan akurasi adalah dua poin persentase; batas ini merupakan keputusan operasional, bukan hukum ilmiah. Non-inferiority hanya didukung bila batas bawah interval 95% selisih adapter-minus-LoRA melebihi −2 poin. Bila interval melewati batas, hasilnya inconclusive; kesamaan mean tidak membuktikan equivalence. Interval dengan lima seed dan test kecil memiliki keterbatasan dan tidak diklaim sebagai uji formal universal.

Keuntungan efisiensi perlu muncul pada biaya total cold-start dan/atau biaya amortized yang dilabeli dengan jelas. Metode yang akurasinya lebih rendah tetap dilaporkan. Linear/LoReFT dan KLUE menjadi pembanding sekunder deskriptif. Akurasi harus disertai macro-F1 bila kelas tidak seimbang. Jangan mengubah margin, primary endpoint, atau data setelah membaca test.

## Akuntansi biaya wajib

Pisahkan waktu memuat model, tokenisasi, ekstraksi fitur, serialisasi cache, training, selection/checkpoint, kalibrasi, dan inferensi test. Laporkan juga waktu tuning semua trial. Cold-start satu model mencakup ekstraksi fitur penuh dan tidak membagi biaya cache seolah-olah gratis. Amortized untuk N head ditulis terpisah dengan N eksplisit. Jika fitur selection dihitung sekali, biaya itu tetap masuk ke cache. LoRA menghitung forward/backward setiap epoch serta selection.

Laporkan cache bytes, ukuran checkpoint, trainable dan total parameters, peak allocated/reserved GPU, serta peak RAM proses bila tersedia. Untuk training head saja, head dapat berjalan CPU; jangan menyamakan nol GPU head-training dengan nol GPU end-to-end. Latency deployment harus memuat forward backbone setiap input baru dan head; latency cache lookup bukan latency inferensi nyata. Ukur tokenisasi dan transfer terpisah, warm-up, sinkronisasi CUDA, median dan p95 pada hardware yang sama. Tidak membandingkan waktu CPU head dengan GPU LoRA sebagai bukti speedup algoritmik.

FP32 CPU dipakai untuk correctness pilot. Target laptop memakai precision backbone yang sama antar metode saat dibandingkan; head/scorer FP32 dan precision detail dicatat. RTX 5050 dan fit sekitar 8GB belum diverifikasi. Perbedaan precision/hardware atau proses bersamaan harus ditandai sebagai confound, bukan digabungkan menjadi satu klaim efisiensi.

## Status implementasi dan batas

Jalur tanpa LoRA, classifier linear, cache, training/save/reload head, dan LoRA trainer sudah tersedia. scripts/run_efficiency_pilot.py hanya diagnostik train/selection CPU; ia bukan runner benchmark lengkap dan belum mengukur peak RAM atau GPU. Checkpoint head memerlukan source metadata dan backbone asli yang sama saat deployment. Cache lama dari LoRA tidak boleh dipakai jalur utama baru.

Runner full-data head dengan early stopping/resume dan evaluator calibration/test linear telah dibuat dan diuji. Run CPU penuh kini dimulai; lihat FULL_DATA_RUN.md. Notebook aktif Empirical_Efficiency.ipynb. Biaya fase dicatat, tetapi subtotal belum mencakup setiap overhead; peak RAM proses bukan peak terisolasi per fase. Pengukuran GPU tetap belum tersedia. Hasil lengkap belum selesai dan tidak digantikan oleh pilot.

## Kontribusi yang boleh diklaim

Kontribusi yang diharapkan adalah bukti empiris terkontrol, protokol biaya yang dapat direproduksi, dan analisis kegagalan pada data Korea. Frozen backbone, LoRA, linear classifier, adapter, dan LoReFT adalah metode terdahulu. Tidak ada klaim arsitektur baru, first-ever Korean Jev, kenaikan 3–5%, atau jaminan jurnal. Hasil null dan biaya cache yang tidak menguntungkan tetap hasil yang harus dilaporkan.
