# Eksekusi full-data yang sedang berjalan

## Proses aktual

Perbandingan dimulai dengan scripts/run_efficiency_study.py pada CPU FP32, empat thread. Folder hasil: runs/full_efficiency_cpu. Ini bukan hasil selesai. Mesin menjalankan PyTorch 2.13.0+cpu pada Intel Core Ultra 7 155U; CUDA tidak tersedia. Jangan menyebut hasil CPU ini sebagai pengukuran RTX 5050.

Matriks penuh meliputi dua dataset dan empat metode trainable. Setiap metode mendapat tiga learning-rate trial seed 42, lalu empat seed tambahan pada rate terpilih: 2 × 4 × (3 + 4) = 56 training run. Original readout dinilai sekali per dataset tanpa training. Semua partisi train dipakai; tidak ada subset 64 contoh.

| Dataset | Train | Selection | Calibration | Test |
|---|---:|---:|---:|---:|
| SentiNeg origin-clean | 2.928 | 400 | 325 | 397 |
| KLUE-NLI | 20.000 | 2.502 | 2.496 | 3.000 |

Audit train/selection/calibration lulus tanpa truncation atau pembuangan: maksimum prompt SentiNeg 85/92/79 token, KLUE 198/172/199. Batas runner 4.096 token tetap dan tidak dipilih dari akurasi test. Partisi test belum dievaluasi pada saat run dimulai.

## Perilaku runner

1. Cache hanya final hidden vector FP32 per contoh untuk train/selection; tidak menyimpan semua token karena head inti tidak membaca konteks token.
2. Cache disimpan per batch dengan checksum, identitas contoh, dan identitas konfigurasi. Potongan lengkap diperiksa saat resume. Orphan yang belum tercatat dihitung ulang.
3. Linear, ordinary adapter, dan LoReFT memakai Trainer yang sama dengan LoRA: effective batch delapan, AdamW, clipping, cap 10 epoch, patience tiga menurut selection NLL, best/last checkpoint, serta resume optimizer/RNG/urutan data.
4. Semua tuning dan fitting diselesaikan dahulu. selected_models.json menyegel pilihan sebelum cache/evaluasi calibration dan test.
5. Temperature hanya dipasang pada calibration. Test melaporkan accuracy, macro-F1, NLL, Brier, ECE, prediksi mentah, dan statistik pasangan adapter–LoRA.
6. Profiling deployment memakai prompt baru, lima warm-up dan 20 pengulangan batch satu. Skor head full-Qwen diperiksa terhadap cache. Latency cache tidak disebut latency deployment.

Semua metode memakai backbone FP32 dalam run CPU ini. CPU cache batch empat, head batch delapan, dan LoRA microbatch satu/accumulation delapan. Perbedaan anggaran parameter tetap dilaporkan. Ini perbandingan metode pada perangkat sama, bukan waktu training yang dipaksakan sama.

## Status dan resume

    python scripts/study_status.py --run-dir runs/full_efficiency_cpu

Log: runs/full_efficiency_cpu/stdout.log dan stderr.log. status.json mencatat PID, fase, dan dataset. history.json dan last.pt mencatat progres tiap trial. Untuk melanjutkan setelah proses berhenti tertib:

    python scripts/run_efficiency_study.py --run-dir runs/full_efficiency_cpu --device cpu --threads 4

Jika laptop mati atau proses dihentikan paksa, periksa PID pada active.lock. Jangan menjalankan dua proses pada folder sama. Pemulihan lock dilakukan hanya ketika PID lama tidak hidup:

    python scripts/run_efficiency_study.py --run-dir runs/full_efficiency_cpu --device cpu --threads 4 --recover-stale-lock

Pemulihan lock memakai psutil. Run CUDA memerlukan folder baru karena perangkat, precision, dan cost harus konsisten sepanjang run. Memindahkan hasil CPU ke GPU tidak menghasilkan perbandingan waktu yang setara.

## Setelah benar-benar selesai

    python scripts/summarize_efficiency_study.py --run-dir runs/full_efficiency_cpu

Perintah ringkasan menolak status yang belum selesai. Output akhir: final_results.json, comparison.csv, COMPARISON.md, serta adapter_minus_lora.json per dataset. Notebook utama: notebooks/Empirical_Efficiency.ipynb. Notebook lama mencatat studi gate terdahulu.

## Pengujian dan keterbatasan

Suite penuh sebelum peluncuran: 96 passed, zero skipped, 34 upstream tokenizer warnings, 126.93 detik. Delapan tes terarah terbaru lulus dalam 26.73 detik, termasuk driver dari training head, calibration, test, dan full-input profiling pada bobot uji kecil. Tes terarah mencakup satu tes driver tambahan yang belum ada saat suite 96 tes dikumpulkan. Jangan menjumlahkan dua suite yang tumpang tindih menjadi 104 tes unik.

Durasi penuh belum diketahui dan dapat memerlukan berhari-hari atau lebih pada CPU. Angka tidak diisi dari pilot. Source-loading/encoding/tokenisasi/serialization phase clocks adalah subtotal terukur; hashing, cache reload, dan orchestration belum termasuk semua subtotal. Sessions per trial menyimpan waktu termasuk construction, selection, dan checkpoint. Hard kill dapat meninggalkan biaya retry tanpa penutup waktu. Peak RAM adalah peak proses sepanjang masa hidup bila tersedia, bukan peak CPU terisolasi per fase. Klaim total cold-start yang lengkap harus mempertimbangkan keterbatasan ini.

Profiling wrapper head juga menghitung original readout sebelum menerapkan head; overhead tersebut termasuk waktu deployment yang dilaporkan. Run ini tidak mengukur energi, VRAM RTX 5050, atau peak memory CPU tiap fase. Jangan mengekstrapolasi hasil ke GPU tanpa pengukuran ulang. Code/script correctness tidak membuktikan hasil empiris, novelty, atau penerimaan jurnal.
