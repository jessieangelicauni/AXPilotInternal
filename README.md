# Keputusan Korea dengan Qwen kecil

**Status 24 Desember 2026.** Arah memori kata (peluruhan memori per kata, bukan per token) gagal uji awal tanpa
training dan dihentikan: memulihkan peluruhan asli hanya mengurangi perubahan jawaban sebesar 4,3%, sedangkan
syaratnya 20%. Lihat [WORD_MEMORY.md](docs/WORD_MEMORY.md). Uji koherensi antarpertanyaan
belum selesai, tetapi model kecil sudah tidak memenuhi aturannya; lihat [COHERENCE_TEST.md](docs/COHERENCE_TEST.md).
Untuk melanjutkan di laptop lain, ikuti [LANJUTKAN.md](docs/LANJUTKAN.md).
Catatan diskusi dan tiga laporan riset: [docs/discussion](docs/discussion/README.md).

Runner studi dengan batas 48 jam: `scripts/run_study.py`. Ukur dahulu kecepatan laptop:

    python scripts/run_study.py speed

## Head sebelumnya: FFN and Sigmoid Attention Classifier

Arsitektur aktif: **Frozen Qwen with an FFN and Sigmoid Attention Classification Head**.

Frozen Qwen Backbone menghasilkan fitur token. Bottleneck FFN, Negation Token
Classifier, Predicate Token Classifier, dan Sigmoid Attention mempelajari
representasi untuk Attention-based Residual Update. Attention Pooling dan
Classification Head menghasilkan probabilitas kelas tetap. Bobot Qwen beku
dan jalur ini tidak memakai LoRA.

Panduan: [ATTENTION_CLASSIFIER.md](docs/ATTENTION_CLASSIFIER.md).
Istilah resmi: [TERMINOLOGY.md](docs/TERMINOLOGY.md).
Hasil tes: [ATTENTION_VERIFICATION.md](docs/ATTENTION_VERIFICATION.md).

    python -m pip install -e ".[data,test]"
    python -m pytest tests/test_attention.py -q
    python examples/attention_synthetic.py

Pemeriksaan GPU dengan bobot Qwen asli dan input/target sintetis:

    python examples/attention_synthetic.py --pretrained --device cuda --length 256 --batch-size 2

Checkpoint head memakai format attention-head-v1 dan dibuat ulang melalui
perintah baru. Contoh default tidak mengunduh bobot. Belum ada bukti peningkatan
akurasi atau novelty yang terkonfirmasi. Anotasi Korea yang diperiksa penutur
asli dan eksperimen konfirmasi masih diperlukan.

Bagian berikut adalah studi empiris sebelumnya. Runner screening dan benchmark
lama bukan runner training untuk classifier aktif. Catatan hasil historis
dipertahankan agar temuan lama tidak dilaporkan sebagai hasil baru.

## Studi empiris sebelumnya

# Korean classification: screening dahulu

Hasil eksperimen dan alasan tiap kandidat belum cukup kuat untuk target Q1 dirangkum dalam [Evaluasi arah riset](docs/Q1_RESEARCH_ASSESSMENT.md).

Mulai dari **[SCREENING.md](docs/SCREENING.md)** dan **notebooks/Screening.ipynb**. Mode screening hanya menggunakan train/selection: classifier linear, train 10%/100%, seed 42–44, dua task. Tidak ada temperature fitting atau akses prepared calibration/test.

    python -m pip install -e ".[data,test]"
    python scripts/download_qwen.py
    python scripts/prepare_data.py --dataset sentineg
    python scripts/prepare_data.py --dataset klue
    python -m pytest -q
    python scripts/run_screening.py --run-dir runs/screening_gpu --device cuda --threads 4
    python scripts/screening_status.py --run-dir runs/screening_gpu
    python scripts/summarize_screening.py --run-dir runs/screening_gpu

CUDA harus tersedia; tidak ada fallback ke CPU. CPU dipilih eksplisit dengan --device cpu dan folder runs/screening_cpu. Panduan instalasi: [NEW_LAPTOP.md](docs/NEW_LAPTOP.md). Notebook tidak otomatis dijalankan oleh perubahan kode ini.

Qwen3-0.6B asli sepenuhnya dibekukan. Cache fitur dipakai bersama; hanya classifier kecil dilatih. Checkpoint/resume dan identitas cache/data dijaga. Probabilitas mentah pada selection yang memilih checkpoint adalah diagnostik, bukan hasil kalibrasi/test independen. Learning rate screening tetap 0.001, bukan pencarian optimizer lengkap. Detail dan batas waktu/memori ada pada panduan screening.

## Benchmark final terpisah

Runner scripts/run_efficiency_study.py dan notebook Empirical_Efficiency.ipynb adalah benchmark lengkap, bukan screening. Keduanya baru dipakai setelah keputusan/protokol konfirmasi ditetapkan. Benchmark mencakup readout, linear dan kontrol LoReFT, train 10/25/50/100%, lima seed, calibration dan test setelah seal. Jangan memakai runner itu untuk screening.

Protokol: [EMPIRICAL_STUDY.md](docs/EMPIRICAL_STUDY.md). Kebutuhan: [PRD.md](docs/PRD.md). Panduan benchmark: [FULL_DATA_RUN.md](docs/FULL_DATA_RUN.md). Langkah berikutnya: [NEXT_STEPS.md](docs/NEXT_STEPS.md). Bukti eksekusi: [VERIFICATION.md](VERIFICATION.md).

Run CPU LoRA lama tetap dihentikan. Kode arsip berada di research/archive. Pilot lama bukan hasil screening baru. Tidak ada klaim arsitektur baru, runtime GPU terjamin, atau penerimaan jurnal. Data, bobot, cache, dan checkpoint besar tidak ikut Git; laptop lain menyiapkan sumber resmi kembali. Naskah IEEE memakai hasil pending sampai eksperimen nyata selesai.
