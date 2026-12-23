# Backbone dan classifier aktif

Sumber: Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca. Model causal decoder memiliki hidden size 1.024, 28 layer, 16 query heads, delapan KV heads, dan tied embedding. Source asli memiliki 596.049.920 parameter dan tidak dilatih.

Runner aktif memakai lora_rank=0: tidak ada modul LoRA pada source. Satu prompt memuat passage, question, seluruh opsi, dan Answer cue; target tidak masuk prompt. Final valid token dipakai sebagai fitur. Cache menyimpan satu vektor final FP32 per contoh dan mereplay skor terhadap model penuh.

Head inti: linear classifier dengan salinan label embedding dan bias nol; ordinary residual MLP adapter rank 16; kontrol LoReFT rank 16 dengan QR orthonormal dan identity start. Linear memiliki 2.050 parameter untuk dua label dan 3.075 untuk tiga label. Adapter memiliki 32.768; LoReFT 32.784. Readout asli tidak dilatih. Parameter backbone tetap nol trainable di seluruh kondisi.

Full-input inference tetap memerlukan Qwen untuk teks baru. Training head dari cache tidak membuktikan inference lebih cepat. Source datatype FP32, batas prompt 4.096, no truncation. Device CUDA harus tersedia secara eksplisit; GPU 8GB belum diverifikasi.

Protokol ukuran data, grup, tuning, dan statistik ada di EMPIRICAL_STUDY.md. Studi gate dan LoRA sebelumnya hanya historis dan bukan fokus aktif. Kontrol LoReFT adalah operator dengan penempatan/protokol kita, bukan reproduksi seluruh eksperimen paper asal.
