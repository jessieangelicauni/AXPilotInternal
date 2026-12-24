# Istilah arsitektur

Nama arsitektur aktif: **FFN and Sigmoid Attention Classifier**.
Deskripsi lengkap: **Frozen Qwen with an FFN and Sigmoid Attention Classification Head**.

| Istilah dalam penjelasan | Nama dalam kode | Tujuan |
|---|---|---|
| Frozen Qwen Backbone | `QwenBackbone` di dalam `AttentionDecisionModel.encoder` | Membuat contextual token embeddings tanpa melatih bobot Qwen. |
| Bottleneck FFN | `ffn_norm`, `ffn_in`, `ffn_out` | LayerNorm, linear, GELU, linear, dan residual connection. |
| Negation Token Classifier | `negation_classifier` | Memprediksi token penanda negasi. |
| Predicate Token Classifier | `predicate_classifier` | Memprediksi token predikat. |
| Sigmoid Attention | `query`, `key`, `attention_logits`, `attention_weights` | Memprediksi hubungan token sumber dan target. |
| Attention-based Residual Update | `value`, `residual_projection`, `ffn_out` | Memperbarui fitur target memakai hasil attention. |
| Attention Pooling | `pool_score`, `pooling_weights` | Merangkum token menjadi satu vektor. |
| Classification Head | `classifier`, `logits`, `probabilities` | Menghasilkan skor kelas dan probabilitas softmax. |

`AttentionConfig.ffn_size` adalah lebar FFN dan juga dimensi query/key/value
pada prototipe ini. Nilai defaultnya 32; hidden size defaultnya 1024.
Tidak ada multi-head attention tambahan pada head ini. Self-attention di dalam
Qwen tetap memakai implementasi Qwen asli dan FFN SwiGLU yang dibekukan.

Sigmoid Attention berbeda dari softmax self-attention standar: setiap pasangan
token mempunyai bobot independen. Arah matriks adalah sumber negasi ke target;
update mengagregasi pesan sumber untuk setiap target.
Attention Pooling tetap memakai softmax di atas token teks valid.

## Nama varian

- `linear`: Linear Classifier dengan mean pooling.
- `mlp`: MLP Classifier dengan mean pooling dan anggaran parameter sebanding.
- `attention_pooling`: Attention Pooling Classifier, tanpa Bottleneck FFN.
- `auxiliary`: Bottleneck FFN dengan Auxiliary Supervision, tanpa residual update dari attention.
- `sigmoid_attention`: FFN and Sigmoid Attention Classifier lengkap.

`attention_mode` bernilai `learned`, `uniform`, atau `shifted`.
Uniform mempertahankan total bobot setiap sumber; shifted menggeser tujuan satu
posisi hanya di antara token valid.

## Nama API dan anotasi

`AttentionConfig`, `AttentionHead`, `AttentionOutput`, dan
`AttentionDecisionModel` adalah nama publik. Loss utama adalah
`classification_loss`. Checkpoint memakai `save_attention_head` dan
`load_attention_head`, dengan format `attention-head-v1`.

Anotasi token memakai `negation_targets` dan `predicate_targets`.
Anotasi hubungan memakai `attention_targets`. Ketiganya memakai 0/1 dan -100
untuk posisi yang belum dianotasi. `make_token_targets` menerima
`negation_spans`, `predicate_spans`, serta `scope_spans` dalam offset karakter.

**Negation scope** tetap merupakan istilah linguistik untuk bagian kalimat yang
dipengaruhi negasi. Istilah ini bukan nama layer. Judul artikel, nama metode
penelitian lain, serta catatan hasil eksperimen historis mempertahankan
identitas aslinya agar rujukan dan bukti tidak berubah.

Perubahan nama tidak mengubah operasi atau jumlah parameter. Checkpoint head
dibuat ulang melalui API baru karena nama tensor dan format checkpoint berubah.
Tidak ada alias atau pemuat kompatibilitas untuk nama API sebelumnya.
