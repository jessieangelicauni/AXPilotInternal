# Dataset resmi dan cara menjalankannya

Kode baru memakai nama fungsi yang langsung: load_data, make_rows, split_train,
save_data. Download membaca JSONL/Parquet; tidak menjalankan dataset script remote.

## Sumber yang dipin

Revision dan nama file ada di configs/data_sources.json. SHA file sumber dan
hasil konversi disimpan di data_info.json agar sumber dapat diperiksa ulang.

| Nama CLI | Sumber resmi | License | Folder |
|---|---|---|---|
| klue | [KLUE](https://huggingface.co/datasets/klue/klue) | CC BY-SA 4.0 | data/klue_nli |
| thunder | [Thunder-KoNUBench](https://huggingface.co/datasets/thunder-research-group/SNU_Thunder-KoNUBench) | CC BY-NC-SA 4.0 | data/thunder_konubench |
| sentineg | [KoBEST](https://huggingface.co/datasets/skt/kobest_v1) | CC BY-SA 4.0 | data/kobest_sentineg |

Lisensi dataset harus dipertahankan bersama atribusi dan ketentuan penggunaan.
Open-source kode tidak menghapus ketentuan data. Model/tokenizer utama sekarang Qwen3-0.6B pinned sebagaimana QWEN.md.

## Setup dan persiapan

    python -m pip install -e ".[data,test]"
    python scripts/prepare_data.py --dataset klue
    python scripts/prepare_data.py --dataset sentineg
    python scripts/prepare_data.py --dataset thunder

Atau --dataset all. Jika satu sumber gagal/gated, sumber lain tetap diproses,
status tersimpan di data/prepare_report.json, dan exit code menjadi nonzero.
Data tidak diganti dengan fixture sintetis. Pengulangan perintah memakai ulang
hasil hanya jika revision, seed, mode, dan SHA output masih cocok. Data yang
berubah tidak ditimpa; gunakan output directory baru untuk protokol berbeda.
--offline hanya menggunakan file yang memang sudah tersedia di cache.

Thunder-KoNUBench memerlukan persetujuan akses pada halaman resminya dan login
Hugging Face di laptop Anda. Gunakan mekanisme login resmi Hugging Face; jangan
menulis token di notebook/repository atau mengirim token di chat. Lingkungan
saat ini menerima HTTP 401 untuk data Thunder, sehingga data aslinya belum diuji.
Adapter Thunder diuji memakai fixture mengikuti schema publik, bukan dipresentasikan
sebagai hasil konversi dataset gated yang sesungguhnya.

## Mapping dan split

### KLUE-NLI

Label dicek dari metadata Parquet: 0 entailment, 1 neutral, 2 contradiction.
State adalah premise; question memuat hypothesis; opsi [함의, 중립, 모순].
Contoh dengan premise sama mendapat group sama. Label integer tidak ditebak.

Sumber pinned memiliki 24.998 train dan 3.000 public validation. Public validation
dipertahankan sebagai **test**; ini development-as-test, bukan official hidden-test
result. Official train dibagi berdasarkan grup menjadi train/selection/calibration.

Hasil seed 42 yang benar-benar dibuat:

| Train | Selection | Calibration | Test | Unused |
|---:|---:|---:|---:|---:|
| 20.000 | 2.502 | 2.496 | 3.000 | 0 |

Seluruh 27.998 baris sumber dipertanggungjawabkan. Rasio grup tidak harus
menghasilkan rasio baris persis 80/10/10. Split ini bukan construction holdout.

### Thunder-KoNUBench

State memakai original_sentence. Pertanyaan meminta negasi yang benar.
standard_negation adalah jawaban sumber; local_negation, contradiction dan
paraphrase menjadi tiga distractor. Posisi jawaban dibuat seimbang, distractor
diacak deterministik, raw_id mengelompokkan sumber terkait. Tidak dibuat
pair_id atau anotasi feature fusion/update baru yang tidak disediakan sumber.

Official validation digunakan untuk selection dan official test dipertahankan.
Official training dibagi train/calibration menurut grup. Konflik grup antar-split
menghasilkan error, bukan penghapusan otomatis atau pengabaian leakage.
Jumlah sumber 2.500/1.000/1.284 berasal dari dataset card; belum diverifikasi
dengan file gated di lingkungan ini.

### KoBEST-SentiNeg

Label sumber 0 negative, 1 positive. Ini **sentiment classification**, bukan
label kebenaran proposisi atau label token negasi. State=sentence, pertanyaan
meminta sentiment; opsi [부정적인 감정, 긍정적인 감정].

Dataset menyediakan test_originated: teks asal untuk transformed test. Pada
revision yang diperiksa, 396 dari 397 teks asal juga berada di official train.
Ini sesuai tujuan benchmark yang menggunakan perubahan negasi; bukan otomatis
bukti bahwa benchmark tidak sah. Studi ini hanya memakai origin_clean:
teks asal yang cocok dipisahkan dari fitting dan ditulis ke unused.jsonl.
Transformed test tetap utuh. Protokol ini berbeda dari training resmi.

Hasil origin_clean seed 42 yang benar-benar dibuat:

| Train | Selection | Calibration | Test | Unused |
|---:|---:|---:|---:|---:|
| 2.928 | 400 | 325 | 397 | 396 |

4.446 primary records dipertanggungjawabkan: 4.050 dipakai pada empat split dan
396 berada di unused.jsonl. Sebanyak 397 reference originals disimpan terpisah
di origin_reference.jsonl. Tidak ada pasangan minimal yang diasumsikan hanya
dari urutan baris. Angka origin_clean tidak dibandingkan langsung dengan hasil
paper yang menggunakan kondisi official tanpa menyatakan perubahan protokol.

## Batas panjang dan GPU

Persiapan baru menghasilkan run_config.json memakai preset Qwen dengan cap
512 token untuk prompt lengkap, microbatch satu, dan gradient checkpointing.
File config lama tidak ditimpa. Gunakan config Qwen eksplisit di bawah agar
konfigurasi eksperimen selalu diketahui.

    python scripts/check_data_lengths.py --data-dir data/klue_nli --local-files-only --include-test
    python scripts/check_data_lengths.py --data-dir data/kobest_sentineg --local-files-only --include-test

Audit Qwen yang sudah dijalankan: prompt KLUE terpanjang 199 token dan SentiNeg
92 token. Tidak ada input di atas 512, tidak ada truncation atau filtering.
Laporan ada di length_check_qwen3.json.

Jika prompt terlalu panjang, laporan mencantumkan ID input. Tetapkan kebijakan
data yang tercatat sebelum training; jangan memotong informasi negasi diam-diam.

## Training satu dataset

    python scripts/train_decision.py --config configs/rtx5050_qwen.json --train data/klue_nli/train.jsonl --selection data/klue_nli/selection.jsonl --variant future --run-dir runs/qwen3/klue/future_r8_seed42

Bandingkan baseline, adapter, local, past, future, dan loreft pada seed dan split yang sama.
Setiap dataset tetap merupakan eksperimen terpisah. compare_runs.py memakai
accuracy pada data tanpa pasangan terverifikasi.
Notebook mengambil config Qwen dari configs, bukan config lama pada folder data.
Notebook belum dieksekusi pada GPU.

## Batas bukti

KLUE dan SentiNeg: file asli berhasil diunduh, dipin, dikonversi, dan diperiksa.
Thunder: akses file asli belum diberikan; hanya adapter/schema fixture diuji.
Tidak ada klaim perbaikan accuracy, generalisasi, novelty atau penerimaan jurnal
dari keberhasilan persiapan data. Group/exact-input audit belum mencakup semua
parafrasa, hubungan lintas bahasa, atau kemungkinan pretraining contamination.
Desain baru memakai fast-tokenizer offsets untuk passage, question, dan tiap opsi. SentiNeg adalah primary task, KLUE dan Thunder secondary. Tidak ada label construction yang dibuat otomatis. Penjelasan efek pada long-form negation memerlukan anotasi Korea yang ditinjau independen.
