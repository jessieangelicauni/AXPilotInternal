# Korean scope-aware decision prototype

Jalur baru menguji hubungan negasi dengan bagian teks yang dipengaruhinya pada
backbone beku, tanpa LoRA. Statusnya adalah prototipe yang dapat diuji, bukan
bukti novelty atau hasil benchmark.

Panduan arsitektur, anotasi, kontrol, dan perintah GPU:
[SCOPE_DECISION.md](docs/SCOPE_DECISION.md).

    python -m pip install -e ".[data,test]"
    python -m pytest tests/test_scope.py -q
    python examples/scope_synthetic.py

Contoh default memakai Qwen acak kecil untuk memeriksa forward/backward dan
checkpoint. Untuk pengukuran bobot asli di GPU, gunakan perintah pretrained
pada panduan. Anotasi Korea dari penutur asli dan eksperimen konfirmasi masih
diperlukan. Bobot dan dataset besar disiapkan kembali dari sumber resmi.

Bagian berikut merekam studi empiris sebelumnya. Runner screening dan benchmark
lama bukan runner training untuk head scope. Catatan eksperimen lama dipertahankan
agar kandidat yang sudah dihentikan tidak diklaim kembali sebagai hasil baru.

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
