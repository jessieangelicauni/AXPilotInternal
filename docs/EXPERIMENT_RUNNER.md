> Fokus aktif sekarang adalah studi efisiensi empiris pada docs/EMPIRICAL_STUDY.md. Bagian gate dan perintah matriks lama di bawah adalah catatan eksperimen terdahulu; bukan protokol benchmark aktif.

# Menjalankan studi konteks

    python scripts/prepare_data.py --dataset sentineg
    python scripts/prepare_data.py --dataset klue
    python scripts/prepare_data.py --dataset thunder
    python scripts/check_data_lengths.py --data-dir data/kobest_sentineg
    python scripts/count_parameters.py

Thunder membutuhkan akses resmi. Perintah data yang gagal tidak mengganti sumber dengan data sintetis.

    python scripts/profile_qwen.py --config configs/rtx5050_qwen.json --variant future --lengths 128 256 512 --warmup 5 --repeats 20 --run-dir artifacts/future_probe
    python scripts/train_decision.py --config configs/rtx5050_qwen.json --train data/kobest_sentineg/train.jsonl --selection data/kobest_sentineg/selection.jsonl --variant future --head-rank 8 --seed 42 --run-dir runs/sentineg/future_r8_seed42

Ulangi baseline, adapter, local, past, future, loreft pada seed 42–46. Untuk head-rank r, adapter biasa dan kontrol LoReFT memakai rank 2r secara otomatis agar anggaran mendekati. Past/future memakai rank sama. Notebook menyediakan matriks utama; gunakan folder baru setiap desain.

Primary comparison adalah future versus past pada SentiNeg. Dataset dan pembanding lain dilaporkan terpisah sebagai secondary/exploratory. Bekukan pengaturan sebelum test; sensitivitas rank memakai selection saja.

    python scripts/evaluate_decision.py --checkpoint runs/sentineg/future_r8_seed42/best.pt --data data/kobest_sentineg/calibration.jsonl --split calibration --output runs/sentineg/future_r8_seed42/calibration.json
    python scripts/evaluate_decision.py --checkpoint runs/sentineg/future_r8_seed42/best.pt --data data/kobest_sentineg/test.jsonl --split test --check-answer-order --calibration-artifact runs/sentineg/future_r8_seed42/calibration.json --output runs/sentineg/future_r8_seed42/test.json

Checkpoint best dipilih selection NLL. Resume memakai --resume dengan folder/config yang sama. Format 4 menolak checkpoint sebelumnya. Temperature hanya dipasang pada calibration. Jawaban diputar/dibalik untuk diagnostik, bukan memilih ulang model.

compare_runs.py --a ... --b ... --output ... membandingkan seed yang cocok. CI resampling seed/grup bukan p-value. Analisis primer ditetapkan sebelum test; interval sekunder bukan bukti multiplicity-adjusted significance.

Profiler menggunakan token sintetis dengan panjang tepat. Latency meliputi forward dan validasi, mengecualikan tokenizer, transfer, loading, backward. CUDA disinkronkan. Allocator peak bukan seluruh penggunaan memori GPU. Tidak ada fallback diam-diam dari CUDA ke CPU.

Untuk diagnostik CPU: jalankan examples/qwen_synthetic.py, lalu gunakan configs/cpu_qwen_smoke.json. Tes integrasi data menerima RUN_DATA_TESTS=1 dan DATA_TEST_CACHE untuk cache resmi yang sudah tersedia.

## Pemeriksaan CPU yang sudah dijalankan

    python scripts/check_cpu.py --output artifacts/cpu_check_new
    python scripts/check_pretrained_cpu.py --local-files-only --output artifacts/pretrained_cpu_check_new

Perintah kedua memakai cache bobot resmi; hapus --local-files-only hanya jika ingin mengunduh sumber yang belum tersedia. Kedua perintah menolak folder output berisi data agar bukti lama tidak tertimpa. Smoke test pretrained memakai dua contoh Korea dan dua update per varian, bukan benchmark.


## Pilot CPU pada data asli

    python scripts/prepare_data.py --dataset sentineg
    python scripts/run_cpu_pilot.py --output runs/cpu_sentineg_pilot_new

Default pilot memilih sekitar 64 contoh train dan 64 selection dengan seed tetap, kelas seimbang, dan grup utuh. Angka dapat sedikit melebihi target bila satu grup berisi beberapa contoh. Pilot memakai FP32, satu epoch, microbatch 1, accumulation 8, dan seed yang sama untuk keenam varian. Partial checkpoint empat langkah dilanjutkan sebelum evaluasi selection.

Pilot tidak mengevaluasi test atau memasang temperature dari calibration. Ini pemeriksaan pembelajaran skala kecil, bukan benchmark akhir atau bukti novelty. Data lengkap tetap tersedia untuk eksperimen utama; subset pilot tidak mengganti protokol full-data.

## Head pada satu backbone bersama yang dibekukan

    python scripts/run_frozen_heads.py --output runs/frozen_sentineg_heads_new
    python scripts/repeat_frozen_heads.py --source-run runs/frozen_sentineg_heads_new --output runs/frozen_sentineg_repeats_new
    python scripts/summarize_frozen_heads.py --run runs/frozen_sentineg_repeats_new
    python scripts/verify_frozen_heads.py --head-dir runs/frozen_sentineg_heads_new

run_frozen_heads.py memuat baseline best.pt dari pilot CPU, membekukan Qwen dan LoRA, menyimpan fitur train/selection sekali, lalu melatih lima jenis head baru. repeat_frozen_heads.py mengulang empat seed tambahan pada cache yang sama. Ini lima seed head pada satu checkpoint backbone, bukan lima seed seluruh pipeline. verify_frozen_heads.py memasang kembali head seed pertama ke Qwen penuh dan membandingkan logits terhadap cache.

src/korean_decision/frozen.py menangani cache, validasi, batch fitur, training head, dan checkpoint head. tests/test_frozen.py menguji replay, frozen weights, metadata, NaN, padding, dan save/reload. summarize_frozen_heads.py menulis tabel CSV/Markdown dari laporan tersimpan.

Setiap head memakai anggaran tetap 20 epoch/160 update, LR 0.001, batch delapan. Checkpoint pilihan memakai selection NLL; epoch terakhir juga dilaporkan. Ini diagnostik subset, bukan pengganti early stopping pada benchmark utama. Checkpoint head memiliki format terpisah dari checkpoint Qwen dan memerlukan checkpoint backbone sumber untuk inferensi lengkap.

Hasil yang sudah dieksekusi dan batas interpretasinya: FROZEN_HEAD_RESULTS.md. Pakai direktori output baru; file eksperimen lama tidak ditimpa.
