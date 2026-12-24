# FFN and Sigmoid Attention Classifier

Status: prototipe PyTorch yang dapat diuji; belum ada bukti peningkatan akurasi
atau novelty yang sudah terkonfirmasi. Lihat [istilah resmi](TERMINOLOGY.md) dan
[verifikasi aktual](ATTENTION_VERIFICATION.md).

## Arsitektur

```text
Input text
  -> Frozen Qwen Backbone
  -> Contextual token embeddings [B, T, D]
  -> Bottleneck FFN + Residual Connection
  -> Token Classification + Sigmoid Attention
  -> Attention-based Residual Update
  -> Attention Pooling
  -> Linear Classifier + Softmax
```

Qwen3-0.6B tetap memiliki causal self-attention dan FFN SwiGLU asli.
Bobotnya dibekukan, tanpa LoRA pada jalur ini.
Vektor terakhir Qwen sudah memiliki akses konteks seluruh prompt; hipotesis
penelitian adalah manfaat cara memakai fitur, bukan hilangnya akses akhir teks.

`AttentionHead` menerima fitur [B,T,D] dan `text_mask` [B,T].
Mask memilih teks bukti, bukan padding, petunjuk tugas, atau token label pilihan.
Untuk NLI, kedua kalimat dapat dipilih sesuai kebijakan yang ditetapkan sebelum
eksperimen. Input tidak boleh dipotong hingga kehilangan negasi yang dianotasi.

Operasi head:
1. `ffn_norm` adalah LayerNorm. `ffn_in` mengubah D ke R, lalu GELU diterapkan.
   `ffn_out` mengubah R kembali ke D. Hasilnya ditambahkan sebagai residual token.
2. `negation_classifier` dan `predicate_classifier` memprediksi label token.
   Keduanya memakai linear layer dan sigmoid.
3. `query` dan `key` memproyeksikan fitur FFN. Scaled dot product, dibagi sqrt(R),
   menghasilkan `attention_logits` [B,T,T]. Sigmoid menghasilkan bobot independen.
   Sumbu pertama adalah sumber negasi; sumbu kedua adalah token target.
4. Bobot attention dikalikan probabilitas negasi. Hasilnya mengagregasi proyeksi
   `value` ke setiap target. Hasil agregasi dibagi satu ditambah jumlah bobot sumber.
5. Attention output dikalikan hasil GELU dari `residual_projection`, lalu
   `ffn_out` mengubahnya kembali ke D. Probabilitas predikat mengatur besar
   residual update pada target. `ffn_out` dipakai bersama dengan Bottleneck FFN.
6. Attention Pooling memakai linear `pool_score` dan softmax atas token valid.
   `classifier` menghasilkan skor kelas tetap, lalu softmax menghasilkan probabilitas.

Sigmoid Attention bukan softmax self-attention standar. Ini juga bukan parse
semantik yang dijamin benar. Tidak ada aturan bahwa semua negasi membalik label.
Head ini tidak mengimplementasikan Jev proprietari, RLCD, atau keputusan
zero-shot untuk sembarang pilihan. Satu forward masih mengandung banyak layer.

## Pembanding dan ablasi

| Kode varian | Nama yang dipakai |
|---|---|
| `linear` | Linear Classifier |
| `mlp` | MLP Classifier |
| `attention_pooling` | Attention Pooling Classifier |
| `auxiliary` | Bottleneck FFN with Auxiliary Supervision |
| `sigmoid_attention` | FFN and Sigmoid Attention Classifier |

MLP memakai jumlah parameter mendekati head lengkap; tidak selalu sama persis.
Auxiliary memakai proyeksi FFN, prediksi token/attention, dan anotasi yang sama.
Proyeksi FFN dibagi dengan classifier agar anotasi benar-benar bisa memengaruhi
fitur keputusan. Kontrol ini tidak memakai residual update dari attention.

`attention_mode="uniform"` meratakan bobot target dengan mempertahankan total
bobot setiap sumber. `attention_mode="shifted"` menggeser tujuan satu posisi
di antara token valid; ini bukan sampel acak independen. Keduanya tetap
menghitung prediktor attention agar loss anotasi sama.

## Loss dan anotasi

`classification_loss` menghitung cross-entropy label keputusan ditambah
`annotation_weight` dikalikan jumlah rata-rata BCE negation, predicate, dan
attention yang tersedia. Setiap BCE dinormalisasi menurut posisi beranotasi.

Forward model tidak menerima anotasi. Anotasi hanya diberikan ke loss:
- `negation_targets`: [B,T].
- `predicate_targets`: [B,T].
- `attention_targets`: [B,T,T].
- 0/1 adalah label; -100 berarti tidak dianotasi.

Tanpa anotasi, classification loss masih dapat backward. Hal itu belum
membuktikan attention yang dipelajari sesuai negation scope manusia.
Softmax juga bukan bukti kalibrasi; temperature fitting belum terhubung ke
jalur classifier baru ini.

`make_token_targets` memakai offset tokenizer dari teks asli serta anotasi
lengkap `negation_spans`, `predicate_spans`, dan `scope_spans`.
`scope_spans[i]` berisi daftar bagian yang dipengaruhi `negation_spans[i]`.
Spasi di depan token BPE diabaikan, sehingga "안" cocok dengan token " 안".
Tandai seluruh kata negasi, misalnya "않았다" atau "없다", bukan akarnya saja: Qwen
menggabungkan akar dengan akhiran, dan batas yang memotong token tetap ditolak.
Span negasi yang bertumpang tindih juga ditolak.
Gunakan fast tokenizer dan jangan mengarang anotasi dari label keputusan.

Anotasi kosong berarti penilai sudah memastikan tidak ada token relevan.
Untuk anotasi parsial, buat tensor -100 lalu isi hanya posisi yang sudah dinilai.
Jangan memakai converter anotasi lengkap pada teks yang belum selesai diperiksa.

## Integrasi backbone

`AttentionDecisionModel` menerima `QwenBackbone` tanpa LoRA. Encoder dipanggil
sekali dengan no_grad dan tetap eval ketika head train. Untuk perbandingan adil,
berikan fitur token dan mask yang sama ke setiap `AttentionHead`.
Cache satu vektor terakhir dari studi lama tidak cukup untuk head token ini.

Head memakai FP32 secara default; backbone boleh BF16.
Jangan mengubah seluruh wrapper menjadi half bila ingin head tetap FP32.
Perubahan prompt memerlukan perhitungan fitur ulang.

## Menjalankan dari root proyek

```powershell
python -m pip install -e ".[data,test]"
python -m pytest tests/test_attention.py -q
python -m pytest -q
python examples/attention_synthetic.py
```

Contoh default memakai Qwen acak sangat kecil tanpa unduhan. Ia memeriksa
forward, backward, optimizer step, gradien finite, dan roundtrip checkpoint.

Untuk pemeriksaan GPU dengan bobot Qwen3-0.6B asli:

```powershell
python examples/attention_synthetic.py --pretrained --device cuda --length 256 --batch-size 2
```

Perintah pretrained dapat mengunduh bobot. Tambahkan `--local-files-only`
untuk melarang unduhan. Target dan input pemeriksaan tetap sintetis; ini bukan
benchmark Korea. Laporan berada di `artifacts/attention_smoke/report.json`.

Waktu pemeriksaan mencakup loading dan checkpoint, bukan latency benchmark.
Peak allocated/reserved PyTorch tidak mencakup seluruh memori driver dan proses
lain. Fit pretrained pada RTX 5050 belum dibuktikan lewat tes CPU.

## Parameter dan resource

Untuk D=1024, R=32, dan tiga kelas, head memiliki 77.862 parameter.
Bobot FP32 sekitar 0,30 MiB. Bobot, gradien, dan dua state AdamW sekitar 1,19 MiB,
sebelum activation dan overhead. Matriks attention berskala B*T*T.

Biaya utama head sekitar O(B*T*D*R + B*T*T*R), ditambah pooling/classifier.
Backbone masih dapat mendominasi waktu dan bobot. Tidak ada klaim bahwa head
lebih cepat daripada linear classifier.

Cache 25.000 contoh, 256 token, D=1024, dan FP16 memerlukan sekitar 13,1 GB
sebelum metadata. Simpan bertahap; jangan menaruh seluruh cache pada GPU.

Checkpoint head menyimpan konfigurasi, varian, attention mode, bobot, dan
identitas backbone dalam format `attention-head-v1`. Identitas harus cocok saat
dimuat. Gunakan commit penuh untuk bobot asli. Metadata identitas berasal dari
pemanggil, bukan hash otomatis isi backbone. Checkpoint ini belum menyimpan
optimizer/RNG atau melanjutkan training lengkap. Buat ulang checkpoint head
melalui API baru setelah penggantian nama.

## Batas penelitian

Belum ada anotasi Korea baru yang diperiksa penutur asli, benchmark training,
hasil kalibrasi, atau pengukuran GPU untuk classifier ini. Synthetic test hanya
membuktikan perilaku komputasi pada jalur yang diuji.

Lakukan anotasi independen, pisahkan sumber/keluarga konstruksi, gunakan kontrol
dengan supervisi sama, lalu uji pada data konfirmasi baru. Test yang sudah
dipakai mengembangkan hipotesis bukan test konfirmasi baru.

FFN, sigmoid, attention, prediksi negation scope, dan residual update sudah
dikenal. Penggantian nama bukan kontribusi ilmiah. Perbandingan terdekat:
- R-BSL: https://aclanthology.org/2023.findings-acl.379/
- CL-GSAN: https://doi.org/10.1016/j.knosys.2023.110575
- Scope ambiguities: https://aclanthology.org/2024.tacl-1.41/
- Korean scope: https://doi.org/10.1016/j.lingua.2025.103998
- ReFT: https://proceedings.neurips.cc/paper_files/paper/2024/hash/75008a0fba53bf13b0bb3b7bff986e0e-Abstract-Conference.html

## File utama

- `attention_head.py`: FFN, token classifier, sigmoid attention, residual update, pooling.
- `attention_model.py`: integrasi backbone beku.
- `attention_loss.py`: classification loss dan annotation loss.
- `attention_data.py`: konversi anotasi karakter ke target token/attention.
- `attention_checkpoint.py`: simpan dan muat checkpoint head.
- `tests/test_attention.py`: pengujian komponen dan integrasi.
- `examples/attention_synthetic.py`: pemeriksaan CPU dan perintah pengukuran GPU.
