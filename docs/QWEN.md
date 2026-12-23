> Fokus aktif sekarang adalah studi efisiensi empiris pada docs/EMPIRICAL_STUDY.md. Bagian gate dan perintah matriks lama di bawah adalah catatan eksperimen terdahulu; bukan protokol benchmark aktif.

# Arsitektur dan landasan desain

Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca dipertahankan: 28 layer, hidden 1024, FFN 3072, 16 query head, 8 key/value head, head dimension 128. LoRA rank 8 dan alpha 16 dipasang pada q_proj/v_proj. Base weights beku; adapter dilatih bersama LoRA.

## Alur
Prompt lengkap -> satu causal Qwen forward -> vektor token dan token terakhir -> context gate -> residual adapter -> skor embedding token A/B/C -> masked softmax.

Fast tokenizer menghasilkan character offsets. Passage, question, dan tiap opsi diberi segment ID berbeda. Instruksi, huruf opsi, dan padding tidak termasuk ringkasan konteks. Segment adalah field prompt, bukan grammatical clause. Future berarti token input yang sudah tersedia, bukan label target atau token generasi mendatang.

## Satu perubahan yang diuji
Query dan key diproyeksikan dari hidden size ke rank 8. Untuk future, tiap key menerima rata-rata key sesudahnya dalam segmen yang sama. Untuk past, rata-rata berasal dari token sebelumnya. Local tidak mendapat ringkasan tambahan. Mean dihitung dengan prefix sums dan batas segmen, tanpa matriks attention token-by-token baru.

Gate memberi kekuatan koreksi. Adapter down -> GELU -> up menghasilkan perubahan fitur yang dipelajari. Up dimulai nol, sehingga head mulai sebagai identity. Tidak ada asumsi negasi harus membalik representasi.

Later token features tetap mengandung causal prefix. Karena itu pembatasan segmen mencegah mean langsung melewati batas field, tetapi tidak memisahkan seluruh informasi antar-field di dalam Qwen.

## Parameter terverifikasi dari config pada meta device

| Varian | Head | Total | Trainable |
|---|---:|---:|---:|
| baseline | 0 | 597196800 | 1146880 |
| adapter | 32768 | 597229568 | 1179648 |
| local | 32777 | 597229577 | 1179657 |
| past | 32785 | 597229585 | 1179665 |
| future | 32785 | 597229585 | 1179665 |
| loreft | 32784 | 597229584 | 1179664 |

Past/future tepat sama. Adapter berbeda 17 parameter, local delapan, dan LoReFT satu. Semua perbedaan dilaporkan; tidak ada bobot tambahan palsu untuk mengejar hitungan. QR pada kontrol LoReFT juga memiliki biaya komputasi sendiri.

Bobot dasar BF16 sekitar 1,192 GB desimal. Bobot trainable FP32, gradien, dan dua state Adam future sekitar 18,87 MB. Ini tidak mencakup aktivasi, workspace, CUDA context, dan peak loading. GPU fit belum diukur.

## Mengapa pertanyaan ini layak diuji
Penelitian Korea tentang postverbal negation memberi alasan menguji arah konteks. ReFT sudah mengubah hidden representations; LLM2Vec sudah menguji bidirectional context. Karena itu novelty bukan gating, low rank, atau bidirectionality sendiri. Kandidat kontribusi adalah hasil perbandingan terkontrol untuk ringkasan future yang sederhana di head keputusan beranggaran kecil. Tidak ada bukti bahwa belum pernah ada implementasi serupa.

Kontrol LoReFT mengikuti operator yang sumbernya diperiksa di PyReFT, tetapi menggunakan QR, identity initialization, final-vector placement, dan LoRA yang sama. Ini bukan replikasi benchmark lengkap.

Checkpoint format 4 menolak desain sebelumnya. Tidak ada migrasi otomatis atau pencampuran hasil eksperimen lama.
