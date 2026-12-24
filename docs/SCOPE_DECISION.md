# Head keputusan dengan hubungan negasi

Status: prototipe arsitektur yang dapat diuji, bukan hasil benchmark atau bukti novelty.
Hasil eksekusi aktual: [SCOPE_VERIFICATION.md](SCOPE_VERIFICATION.md).
Kode lama gated update tetap tersedia sebagai implementasi historis.
Runner lama `scripts/train_decision.py` belum memakai head ini.

## Tujuan

Menguji apakah hubungan negasi dengan bagian teks yang dipengaruhinya membantu
classifier kecil pada backbone yang sama dan dibekukan. Tidak ada klaim bahwa
token terakhir Qwen kehilangan akses ke akhir prompt. Hipotesisnya adalah manfaat
cara memakai fitur, bukan penambahan akses konteks.

Model menerima fitur token [B, T, D] dan mask bukti [B, T]. Mask bukti tidak
boleh berisi padding, petunjuk tugas, atau token label jawaban. Untuk NLI, kedua
kalimat boleh menjadi bukti. Kebijakan pemisahan segmen harus ditetapkan sebelum
eksperimen. Pemotongan input tidak boleh membuang negasi yang dianotasi.

## Operasi yang diimplementasikan

1. LayerNorm, proyeksi D ke R, dan GELU menghasilkan fitur hubungan kecil.
2. Fitur kecil diproyeksikan kembali ke D sebagai residual token bersama.
   Dua layer linear memprediksi cue negasi dan predikat dari fitur tersebut.
   Residual token ini juga dipakai kontrol auxiliary sehingga anotasi dapat
   melatih representasi yang benar-benar dipakai classifier pembanding.
3. Proyeksi query dan key menghasilkan skor hubungan [B, T, T], dibagi sqrt(R).
   Sumbu pertama adalah sumber negasi, sumbu kedua adalah token yang dipengaruhi.
   Sigmoid digunakan karena satu negasi dapat memengaruhi beberapa token.
4. Bobot hubungan dikalikan probabilitas cue. Nilai operator dari setiap sumber
   dijumlahkan pada target. Hasil dibagi satu ditambah jumlah bobot sumber.
5. Pesan tersebut dikalikan fitur target setelah GELU, diproyeksikan ke D, lalu
   dikalikan probabilitas predikat dan ditambahkan sebagai residual.
6. Attention pooling merangkum fitur hasil update. Layer linear dan softmax
   menghasilkan label tugas, misalnya entailment, contradiction, atau neutral.

Tidak ada aturan bahwa setiap negasi membalik seluruh label. Hubungan bukan parse
semantik yang dijamin benar; prediksi dan manfaatnya harus diukur. Anotasi tidak
diterima oleh forward model. Anotasi hanya masuk ke fungsi loss.

Head ini tidak mengimplementasikan Jev proprietari, RLCD, atau keputusan zero-shot
untuk sembarang pilihan. Jumlah kelas tetap ditentukan oleh tugas. Satu forward
tetap mengandung banyak operasi layer, bukan satu operasi komputasi.

## Pembanding dan ablasi

- `linear`: mean pooling dan classifier linear.
- `mlp`: mean pooling dan MLP, dengan jumlah parameter mendekati head scope.
- `attention`: attention pooling dan classifier yang sama seperti readout scope.
- `auxiliary`: prediksi cue, predikat, dan scope dengan anotasi sama serta
  residual token bersama. Tidak memakai pesan hubungan untuk mengubah keputusan.
  Mengontrol keuntungan dari supervisi tambahan dan proyeksi token.
- `scope`: mekanisme hubungan dan residual lengkap.
- `binding_mode="uniform"`: bobot setiap sumber disebar rata pada token target
  valid sambil mempertahankan total bobot sumber tersebut.
- `binding_mode="shuffled"`: tujuan hubungan digeser satu posisi di urutan token valid.

Shuffled adalah ablasi deterministik pergeseran, bukan sampel acak independen.
Ablasi seragam dan shuffled tetap menghitung prediktor hubungan untuk menerima
loss anotasi yang sama. Bandingkan keduanya pada biaya implementasi aktual.
MLP mendekati, bukan selalu tepat menyamai jumlah parameter.

## Anotasi dan loss

`make_scope_targets` memakai teks asli, offset tokenizer, dan anotasi lengkap
cue/predikat/scope pada satu contoh. Gunakan tokenizer fast dengan offset asli.
Batas anotasi yang memotong token ditolak. Jangan memaksa offset subword yang salah.

`cues` berisi span karakter cue; `predicates` berisi span predikat.
`scopes[i]` adalah daftar span yang dipengaruhi `cues[i]`.
Satu cue dapat mempunyai beberapa span terpisah. Span cue yang tumpang tindih
ditolak oleh prototipe ini. Anotasi kosong harus berarti penilai sudah memastikan
tidak ada cue/predikat, bukan data yang belum diperiksa.

Target 0/1 dipakai hanya untuk posisi yang sudah dianotasi; -100 berarti tidak
dianotasi. Baris scope non-cue dan padding tetap -100. Untuk anotasi parsial,
bangun tensor -100 lalu isi posisi yang diperiksa; jangan memakai converter
anotasi lengkap pada contoh yang belum selesai dinilai.

Loss total adalah cross-entropy label ditambah bobot anotasi dikalikan jumlah
rata-rata BCE cue, BCE predikat, dan BCE scope yang tersedia.
Setiap komponen dinormalisasi sendiri menurut jumlah posisi beranotasi.
Tanpa anotasi, classifier tetap dapat backward tetapi scope belum mempunyai bukti
bahwa hubungan yang dipelajarinya sesuai bahasa. Softmax bukan bukti kalibrasi;
temperature scaling dan evaluasi kalibrasi belum diimplementasikan pada jalur baru.

## Integrasi

`ScopeDecisionModel` menerima `QwenBackbone` yang bersih tanpa LoRA.
Backbone dibekukan dan tetap eval saat head train. Encoder dipanggil sekali
dengan no_grad. Untuk perbandingan yang identik, simpan satu set fitur dan mask
yang sama, lalu berikan ke setiap `ScopeHead`.

Head memakai FP32 secara default, sementara backbone boleh BF16.
Jangan mengubah seluruh wrapper menjadi half jika ingin mempertahankan head FP32.
Prompt yang berbeda atau urutan pilihan yang berbeda memerlukan penghitungan
fitur ulang; cache tidak boleh dipakai dengan key yang mengabaikan perbedaan itu.

## Menjalankan

Dari root proyek:

```powershell
python -m pip install -e ".[test]"
python -m pytest tests/test_scope.py -q
python -m pytest -q
python examples/scope_synthetic.py
```

Contoh default memakai Qwen acak yang sangat kecil, tanpa unduhan.
Contoh menjalankan forward, backward, optimizer step, pemeriksaan gradien,
dan roundtrip checkpoint head.

Pengukuran untuk laptop GPU dengan bobot Qwen3-0.6B asli:

```powershell
python examples/scope_synthetic.py --pretrained --device cuda --length 256 --batch-size 2
```

Perintah pretrained dapat mengunduh bobot yang belum tersedia.
Tambahkan `--local-files-only` untuk melarang unduhan.
Angka yang dicetak menyebut model, bentuk input, parameter, waktu satu pemeriksaan,
serta peak allocated/reserved PyTorch. Waktu ini bukan latency benchmark;
mencakup loading dan pemeriksaan checkpoint. Peak PyTorch tidak mencakup semua
memori driver atau proses lain. Tidak ada klaim bahwa 8 GB sudah teruji pada CPU.

Untuk D=1024, R=32, dan tiga kelas, head scope mempunyai 77.862 parameter.
Bobot FP32 sekitar 0,30 MiB. Bobot, gradien, dan dua state AdamW sekitar
1,19 MiB sebelum activation dan overhead. Matriks hubungan berskala B*T*T.
Total biaya head mencakup proyeksi D ke R dan R ke D serta perkalian hubungan,
sekitar O(B*T*D*R + B*T*T*R); attention pooling dan classifier menambah biayanya.
Backbone masih mendominasi bobot dan dapat mendominasi waktu. Tidak ada bukti
bahwa head ini lebih cepat daripada linear head.

Cache semua fitur token juga dapat mahal di RAM/disk: 25.000 contoh dengan
256 token, D=1024, dan FP16 membutuhkan sekitar 13,1 GB sebelum metadata.
Gunakan batch kecil dan penyimpanan bertahap, bukan menaruh seluruh cache di GPU.

Checkpoint menyimpan head, konfigurasi, varian, ablasi, dan identitas backbone.
Pemuat menolak identitas yang berbeda. Gunakan commit penuh untuk bobot asli.
Checkpoint ini belum menyimpan optimizer/RNG atau melanjutkan training lengkap.
Nilai identitas adalah metadata yang diberikan pemanggil, bukan hash otomatis
atas isi backbone.

## Batas penelitian

Belum ada anotasi Korea baru yang diperiksa penutur asli, training pada dataset
nyata, pengukuran RTX 5050, atau hasil akurasi/kalibrasi untuk prototipe ini.
Anotasi dan label buatan pada smoke test hanya memeriksa aliran tensor.

Rencana minimum: anotasi independen, split berdasarkan sumber dan keluarga
konstruksi, kontrol dengan supervisi yang sama, tiga seed screening, kemudian
konfirmasi pada data baru yang belum dipakai mengembangkan ide. Test lama yang
sudah dieksplorasi tidak menjadi test konfirmasi baru.

Prediksi scope, structured attention, dan modifikasi hidden representation sudah
diteliti. Kode ini belum membuktikan bahwa mekanismenya merupakan novelty:
- R-BSL, Findings ACL 2023: https://aclanthology.org/2023.findings-acl.379/
- CL-GSAN, Knowledge-Based Systems 2023: https://doi.org/10.1016/j.knosys.2023.110575
- Scope ambiguities, TACL 2024: https://aclanthology.org/2024.tacl-1.41/
- Korean scope, Lingua 2025: https://doi.org/10.1016/j.lingua.2025.103998
- ReFT, NeurIPS 2024: https://proceedings.neurips.cc/paper_files/paper/2024/hash/75008a0fba53bf13b0bb3b7bff986e0e-Abstract-Conference.html

Hentikan kandidat bila hubungan yang dipelajari tidak memberi manfaat terkontrol,
atau metode terdekat sudah mencakup mekanisme yang sama. Tidak ada jaminan Q1.

## Struktur modul baru

- `src/korean_decision/scope_head.py`: konfigurasi, operasi hubungan, pooling,
  classifier, kontrol, dan hitungan parameter.
- `src/korean_decision/scope_loss.py`: CE label dan BCE anotasi parsial.
- `src/korean_decision/scope_model.py`: integrasi satu panggilan backbone beku.
- `src/korean_decision/scope_data.py`: konversi span karakter ke target token.
- `src/korean_decision/scope_checkpoint.py`: simpan/muat head beserta identitas backbone.
- `tests/test_scope.py`: pemeriksaan perilaku, validasi, masking, gradien,
  supervisi bersama, presisi BF16/FP32, dan checkpoint.
- `examples/scope_synthetic.py`: pemeriksaan offline dan pengukuran GPU pretrained.
- `artifacts/scope_smoke/`: keluaran lokal yang tidak dimasukkan ke Git.
