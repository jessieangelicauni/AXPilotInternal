# Menjalankan FFN and Sigmoid Attention Classifier di laptop lain

Nama API dan file mengikuti [TERMINOLOGY.md](TERMINOLOGY.md).
Setelah menyiapkan PyTorch CUDA sesuai petunjuk lingkungan di bawah, jalankan
dari root repo:

    python -m pip install -e ".[data,test]"
    python -m pytest tests/test_attention.py -q
    python examples/attention_synthetic.py
    python examples/attention_synthetic.py --pretrained --device cuda --length 256 --batch-size 2

Perintah terakhir dapat mengunduh bobot Qwen3-0.6B dan memakai input/target
sintetis. Baca [ATTENTION_CLASSIFIER.md](ATTENTION_CLASSIFIER.md) untuk arti
angka memori, checkpoint baru, serta batas pengujian.

## Lingkungan dan studi empiris sebelumnya

# Menjalankan di laptop lain

## Clone dan lingkungan Python

Gunakan Python 3.11 yang juga dipakai pada pemeriksaan lokal. Dari terminal:

    git clone https://github.com/jessieangelicauni/AXPilotInternal.git
    cd AXPilotInternal
    python -m venv .venv

Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

Linux:

    source .venv/bin/activate

Pasang PyTorch dengan dukungan CUDA memakai perintah yang sesuai OS/GPU dari [selector resmi PyTorch](https://pytorch.org/get-started/locally/). Lakukan ini sebelum memasang proyek. Jangan memakai environment PyTorch CPU laptop lama untuk menjalankan GPU. Lalu:

    python -m pip install -e ".[data,test]" jupyterlab ipykernel
    python -c "import torch; print(torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available(); x=torch.randn(64,64,device='cuda'); print((x@x).mean().item()); torch.cuda.synchronize()"

Perintah terakhir harus berhasil pada laptop GPU. Kegagalan menunjukkan setup CUDA/kernel belum siap; jangan menggantinya diam-diam dengan CPU. Ukuran model yang muat pada RTX 5050 sekitar 8GB belum diverifikasi.

## Data dan bobot

    python scripts/download_qwen.py
    python scripts/prepare_data.py --dataset sentineg
    python scripts/prepare_data.py --dataset klue
    python scripts/check_data_lengths.py --data-dir data/kobest_sentineg --max-length 4096 --local-files-only
    python scripts/check_data_lengths.py --data-dir data/klue_nli --max-length 4096 --local-files-only
    python -m pytest -q

Unduhan memerlukan internet dan akses sumber resmi. Model dan dataset menggunakan revision yang dipin. download_qwen.py mengunduh ke artifacts/hf_cache tanpa memuat model ke RAM. Runner kemudian memakai cache lokal dan tidak mengganti sumber gagal dengan bobot acak atau data sintetis.

Default pytest memakai tes lokal; tes integrasi bobot/data resmi diaktifkan terpisah melalui RUN_QWEN_TESTS dan RUN_DATA_TESTS setelah cache tersedia. Tes yang skipped bukan bukti lulus integrasi.

## Menjalankan screening GPU terlebih dahulu

    python scripts/run_screening.py --run-dir runs/screening_gpu --device cuda --threads 4

Atau buka:

    python -m jupyterlab notebooks/Screening.ipynb

Pilih kernel .venv yang sama. Notebook memakai default cuda dengan folder runs/screening_gpu dan menolak CUDA yang tidak tersedia. Semua path dalam notebook relatif terhadap proyek. Untuk CPU, ubah device dan folder secara eksplisit; jangan mencampur kedua perangkat dalam satu run.

Studi aktif hanya melatih classifier kecil dari fitur Qwen beku. Screening memakai dua fraksi train, tiga seed, classifier linear, dengan FP32 yang sama untuk seluruh head. Ia berhenti pada selection tanpa temperature fitting/calibration/test. BF16/FP16 tidak otomatis diaktifkan; mengubah precision adalah protokol baru dan harus konsisten untuk semua pembanding. Full-data tetap dapat memerlukan waktu lama. OOM/failure dicatat dan tidak diganti subset atau device lain secara otomatis.

## Status, resume, dan hasil

    python scripts/screening_status.py --run-dir runs/screening_gpu

Setelah proses berhenti tertib, jalankan kembali perintah studi yang sama; checkpoint/cached chunks yang valid dipakai ulang. Jika laptop mati paksa, gunakan --recover-stale-lock hanya setelah PID lama sudah tidak hidup. Proses aktif tidak boleh dijalankan dua kali pada folder yang sama.

Setelah benar-benar selesai:

    python scripts/summarize_screening.py --run-dir runs/screening_gpu

Ringkasan screening menolak run yang belum selesai dan jelas berlabel selection-only. Protokol dan batasnya ada di SCREENING.md. Benchmark final dengan empat fraksi/lima seed ada di EMPIRICAL_STUDY.md dan FULL_DATA_RUN.md; jangan jalankan sebelum keputusan screening dan protokol konfirmasi ditetapkan.

## Yang ada dan tidak ada di Git

Kode, konfigurasi, tes, notebook tanpa hasil eksekusi, ringkasan pilot, sumber LaTeX, PDF, dan paket Overleaf disimpan di Git. Folder data/, artifacts/, runs/, environment, serta checkpoint/cache besar diabaikan. Laptop baru mengunduh data dan bobot sendiri, lalu memulai eksperimen baru. Progres CPU laptop lama tidak otomatis berpindah lewat git pull.

Untuk reproduksi lebih ketat, catat git rev-parse HEAD dan python -m pip freeze pada laptop baru, lalu simpan bersama hasil. Torch/transformers/software juga dicatat pada checkpoint. Run LoRA CPU lama telah dihentikan. Screening dataset asli dan benchmark frozen-feature belum dijalankan penuh; hasil GPU belum tersedia.
