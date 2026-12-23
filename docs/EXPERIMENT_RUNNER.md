# Menjalankan studi inti

    python scripts/prepare_data.py --dataset klue
    python scripts/prepare_data.py --dataset sentineg
    python scripts/prepare_data.py --dataset thunder
    python scripts/check_data_lengths.py --data-dir data/klue_nli

Gunakan konfigurasi configs/rtx5050_qwen.json dan GPU PyTorch yang tersedia. Tidak ada fallback CUDA diam-diam ke CPU.

    python scripts/profile_qwen.py --config configs/rtx5050_qwen.json --variant gated --run-dir artifacts/gpu_probe
    python scripts/train_decision.py --config configs/rtx5050_qwen.json --train data/klue_nli/train.jsonl --selection data/klue_nli/selection.jsonl --variant gated --seed 42 --run-dir runs/klue/gated42

Ulangi baseline, gated, mlp dengan seed 42–46, lalu ablasi identity, gated_linear, residual_mlp untuk gated. Samakan data, prompt, revision, LoRA, dan anggaran training. Bekukan pengaturan setelah pilot dan sebelum melihat test. Ukur sensitivitas urutan jawaban dengan memetakan prediksi kembali ke jawaban asli.

Checkpoint best dipilih oleh selection NLL. last dan partial menyimpan optimizer, RNG, urutan data, dan cursor. Resume memakai --resume runs/klue/gated42/last.pt dengan konfigurasi dan folder yang sama. --stop-after-steps memungkinkan pemeriksaan partial.

    python scripts/evaluate_decision.py --checkpoint runs/klue/gated42/best.pt --data data/klue_nli/calibration.jsonl --split calibration --output runs/klue/gated42/calibration.json
    python scripts/evaluate_decision.py --checkpoint runs/klue/gated42/best.pt --data data/klue_nli/test.jsonl --split test --calibration-artifact runs/klue/gated42/calibration.json --output runs/klue/gated42/test.json

Temperature hanya dipasang pada calibration, lalu dibekukan. Laporkan accuracy, NLL, Brier, ECE, reliability, serta biaya komputasi. compare_runs.py memakai --a dan --b berisi laporan test untuk seed yang cocok, --output untuk tujuan. Lihat --help. Bootstrap seed dan grup memberi CI selisih accuracy, bukan p-value.

Checkpoint format 2 memeriksa identitas backbone dan tensor. Backbone pretrained yang dipin menyimpan adapter/modul trainable; model diagnostik lokal memakai checkpoint penuh. Data train, selection, calibration, test tidak boleh bocor lewat ID, grup, atau input identik.
