# Hasil pilot CPU SentiNeg

Ini pilot eksploratori pada data asli, bukan benchmark test atau bukti novelty.

- Qwen3-0.6B pinned, FP32, CPU empat thread.
- Train 64 dan selection 64, masing-masing 32 contoh per kelas.
- Grup utuh, seed 42, satu epoch, delapan update optimizer per varian.
- Microbatch satu, accumulation delapan, learning rate 0.0001, LoRA rank delapan, head rank dasar delapan.
- Partial checkpoint empat update dilanjutkan hingga selesai pada semua varian.
- Test dan calibration tidak dievaluasi.

| Varian | Akurasi selection | NLL selection | Benar/64 |
|---|---:|---:|---:|
| baseline | 84.38% | 0.441234 | 54 |
| adapter | 84.38% | 0.429963 | 54 |
| local | 84.38% | 0.439690 | 54 |
| past | 84.38% | 0.440276 | 54 |
| future | 84.38% | 0.439837 | 54 |
| loreft | 85.94% | 0.387322 | 55 |

Baseline awal sebelum adaptasi: accuracy 53.125%, NLL 1.884569. Setelah training, baseline mencapai 84.375%. Ini menunjukkan pembelajaran, bukan keunggulan head usulan.

Future, past, local, adapter biasa, dan baseline menghasilkan prediksi kelas yang sama pada seluruh 64 contoh. LoReFT memperbaiki satu kesalahan tambahan. Tidak ada klaim signifikansi dari perbedaan satu contoh.

## Ablation inference pada backbone terlatih yang sama

| Varian | Akurasi dengan head | Akurasi tanpa head | NLL dengan | NLL tanpa | Jawaban berubah |
|---|---:|---:|---:|---:|---:|
| adapter | 84.38% | 84.38% | 0.429963 | 0.403571 | 0 |
| local | 84.38% | 84.38% | 0.439690 | 0.432831 | 0 |
| past | 84.38% | 84.38% | 0.440276 | 0.435153 | 0 |
| future | 84.38% | 84.38% | 0.439837 | 0.434867 | 0 |
| loreft | 85.94% | 89.06% | 0.387322 | 0.316087 | 2 |

Future mengubah fitur rata-rata sekitar 0.0341% relatif terhadap norm fitur awal. Gate mean 0.3860, standard deviation antar-contoh 0.0306.

Ablation ini hanya menghilangkan head saat inference pada backbone yang dilatih bersama head. Ini tidak menghapus kemungkinan pengaruh head terhadap optimisasi LoRA selama training.

## Interpretasi

Tidak ditemukan kegagalan training atau nilai nonfinite pada pilot. Namun, pilot belum mendukung keuntungan klasifikasi future-context gating dibanding kontrol. Kenaikan terhadap checkpoint awal dapat dicapai oleh LoRA baseline.

Satu seed, hanya 64 selection, dan delapan update terlalu terbatas untuk menerima atau menolak hipotesis secara umum. Data ini juga tidak menjawab klaim grammatical scope atau postverbal-negation tanpa anotasi independen.

Langkah berikutnya yang relevan adalah memisahkan efek head dari co-adaptation LoRA, lalu menguji anggaran training dan beberapa seed yang memadai. Pengujian yang lebih besar tetap harus menjaga test untuk protokol akhir. Tidak ada dasar untuk menjanjikan penerimaan jurnal.

## Bukti lokal

- runs/cpu_sentineg_pilot/pilot_report.json
- runs/cpu_sentineg_pilot/summary.csv
- runs/cpu_sentineg_pilot/paired_counts.json
- runs/cpu_sentineg_pilot/selection_errors.json
- runs/cpu_sentineg_pilot/head_effect.json

Waktu per varian mencakup loading, training, checkpoint, dan evaluasi. Jangan membacanya sebagai latency inferensi atau bukti efisiensi GPU.
