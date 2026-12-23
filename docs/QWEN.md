# Arsitektur inti

Qwen3-0.6B dipin pada revision c1899de289a04d12100db370d81485cdf75e47ca. Konfigurasi resmi: 28 layer, hidden size 1024, feed-forward 3072, 16 query head, 8 key/value head, dan head dimension 128.

Satu prompt memuat passage, pertanyaan, dan semua pilihan A/B/C. Prompt diakhiri Answer: tanpa label target. Satu forward Qwen menghasilkan representasi token. Model mengambil token valid terakhir lalu menghitung skor memakai embedding label yang terikat dengan output head. Softmax hanya mencakup pilihan valid. Tidak ada generate().

LoRA rank 8, alpha 16 dipasang pada q_proj dan v_proj. Bobot dasar tetap beku. Adapter memakai FP32; preset GPU memakai bobot dasar BF16. Presisi harus disesuaikan dengan dukungan GPU.

## Perubahan yang diuji

Gated update memakai projected dot product dan sigmoid untuk memberi bobot token. Sigmoid kedua menghasilkan gate token. Rata-rata gate berbobot menentukan kekuatan perubahan representasi terakhir. Arah perubahan dinormalisasi, lalu komponen sepanjang arah itu dikurangi dua kali dengan kekuatan gate.

Saat gate satu, model membalik komponen fitur sepanjang satu arah yang dipelajari; operasi ini sudah dikenal dalam penelitian representasi. Saat gate nol, fitur tetap. Gate antara nol dan satu tidak menjamin panjang vektor tetap atau inverse diri sendiri. Gate tidak dilatih memakai anotasi linguistic scope, sehingga tidak boleh diklaim menemukan scope.

Hipotesis riset: pembatasan arah update membantu keputusan Korea dengan data terbatas. Ini belum terbukti. main.tex membedakan bukti motivasi dari bukti hasil yang masih diperlukan. Refleksi, sigmoid, LoRA, dan Qwen bukan penemuan baru proyek ini.

Baseline memakai scorer langsung. Matched MLP mengontrol tambahan kapasitas. Ablasi identity, gated_linear, residual_mlp menguji aturan update.

## Parameter dan memori

| Varian | Total | Trainable |
|---|---:|---:|
| Baseline | 597196800 | 1146880 |
| Gated | 599296001 | 3246081 |
| Matched MLP | 599295999 | 3246079 |

Hitungan berasal dari konfigurasi resmi di meta device, bukan eksekusi bobot pretrained penuh. Matched MLP berbeda dua parameter dari gated.

Bobot dasar BF16 sekitar 1.192 GB desimal. Gated membutuhkan sekitar 51.94 MB untuk bobot trainable FP32, gradien, dan dua state Adam. Angka ini tidak mencakup aktivasi, workspace, allocator, tokenizer, atau puncak pemuatan. GPU fit harus diukur lewat profile_qwen.py pada laptop tujuan.
