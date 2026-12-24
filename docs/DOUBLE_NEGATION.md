# Uji awal negasi ganda Korea

**Hasil: lulus.** Qwen3.5-0.8B dan 2B memahami kalimat biasa dan negasi tunggal, tetapi sering salah membaca negasi ganda.
Uji ini hanya membuktikan bahwa masalahnya ada. Belum ada bukti bahwa layer baru dapat memperbaikinya.

## Pertanyaan

Kalimat "참석하지 않은 것은 아니다" berarti orang itu hadir: dua negasi saling membatalkan. Apakah model lebih sering salah
pada kalimat seperti ini daripada pada kalimat sepanjang itu tanpa negasi, dengan jawaban benar yang sama?

## Cara uji

- 48 peristiwa, 9 bentuk kalimat, 2 format soal, masing-masing dengan kedua urutan pilihan. Tidak ada training.
- Label ditentukan oleh jumlah negasi dalam kalimat yang dibentuk. Kalimat ditulis untuk uji ini, bukan dari korpus.
- Aturan di [konfigurasi](../configs/double_negation_test.json) di-commit sebelum model dinilai. Dua subjek diganti
  setelah commit pertama karena partikelnya salah, juga sebelum ada model yang dinilai. Setelah itu runner diubah agar
  bisa dilanjutkan dan keterangan data diperjelas; kalimat dan aturan tidak berubah.

## Hasil

| Model | Tanpa negasi | Negasi tunggal | Negasi ganda | Selisih [95%] |
|---|---|---|---|---|
| Qwen3.5-0.8B | 98,4% | 94,8% | 9,9% | 88,5 poin [83,3; 93,2] |
| Qwen3.5-2B | 99,5% | 100% | 49,5% | 50,0 poin [39,6; 59,9] |

Syarat lulus adalah selisih minimal 10 poin, interval di atas 0, dan arah yang sama pada kedua format soal. Kedua model
memenuhinya. [Hasil agregat](../research/results/double_negation_test.json) · [Skor per soal](../research/run_records/double_negation_test/)

## Batas

- Model 2B jauh lebih baik daripada 0,8B, jadi model yang lebih besar mungkin tidak memiliki masalah ini.
- Hanya dua pola negasi ganda yang diuji. "않은 것은 아니다" sering bernuansa "bukan berarti tidak sama sekali"; uji ini hanya
  menilai apakah peristiwanya terjadi.
- 48 peristiwa ini sekarang menjadi data pengembangan dan tidak boleh dipakai sebagai test akhir.

## Uji kedua: head biasa melawan layer pembatal

**Hasil: lulus, dengan satu peringatan besar.** Semua head dilatih di atas fitur beku pada kalimat yang memuat paling
banyak satu kata negasi, lalu diuji pada kalimat dengan dua kata negasi dan kata kerja baru (40 kata kerja, 10 seed).
[Aturan](../configs/cancellation_test.json) di-commit sebelum head apa pun dinilai pada negasi ganda.

Ukuran utama adalah balanced accuracy: pasangan negasi yang saling membatalkan (jawaban ya) dan kalimat dengan dua kata
negasi tetapi hanya satu yang mengenai orang yang ditanyakan (jawaban tidak). Selalu menjawab "ya" menghasilkan 50%.

| Head | 0.8B | 2B |
|---|---|---|
| Biasa (pooling + MLP) | 42,2% | 39,8% |
| Pembanding belajar (detektor sama, jumlah negasi, MLP) | 48,6% | 41,6% |
| **Layer pembatal** | **83,8%** | **82,1%** |
| Acuan: head biasa yang dilatih juga dengan negasi ganda | 95,8% | 94,8% |

Selisih terkecil terhadap pembanding adalah 35,2 poin [30,6; 39,3]; syaratnya 5 poin. Pada bentuk yang sudah dilihat,
layer kehilangan kurang dari 1 poin.

**Peringatan.** Menambahkan contoh negasi ganda ke training lebih baik daripada layer ini. Paper tidak boleh mengklaim
bahwa layer ini cara terbaik untuk negasi ganda. Klaim yang mungkin hanya generalisasi tanpa contoh kombinasi tersebut.
Kelemahan lain: hanya 59% dan 65% benar bila negasi orang lain muncul lebih dahulu, dan 52% pada negasi tiga lapis di 2B.
Semua label di sini sama dengan paritas negasi, yaitu kondisi yang paling menguntungkan layer.

[Hasil lengkap](../research/results/cancellation_test.json) · Ulangi: `python scripts/run_cancellation_test.py --device cuda`

## Uji ketiga: negasi ganda dan jawaban "응/아니" sekaligus

**Hasil: berhenti menurut aturan yang di-commit.** Keunggulan layer besar, tetapi pada Qwen3.5-0.8B layer kehilangan
2,6 dan 2,8 poin pada bentuk yang sudah dilihat, sedangkan batasnya 2 poin. Qwen3.5-2B memenuhi semua syarat.
Pertanyaannya: setelah "회의에 안 갔어?", jawaban "아니" berarti orang itu pergi. Satu head dilatih untuk kedua masalah,
paling banyak satu kata negasi per contoh, dan diuji pada 40 kata kerja baru.
[Aturan](../configs/short_answer_test.json) · [Hasil lengkap](../research/results/short_answer_test.json)

| Balanced accuracy | Negasi ganda 0.8B | Negasi ganda 2B | 응/아니 0.8B | 응/아니 2B |
|---|---|---|---|---|
| Head biasa | 46,7% | 49,0% | 49,9% | 47,3% |
| Pembanding belajar | 47,0% | 45,2% | 50,0% | 50,0% |
| **Layer pembatal** | **80,4%** | **72,6%** | **90,6%** | **91,1%** |
| Acuan: head biasa dengan contoh kombinasi | 97,8% | 94,9% | 98,1% | 99,2% |
| Acuan: layer dengan contoh kombinasi | 93,1% | 95,7% | 96,0% | 93,7% |

Bila semua head mendapat contoh kombinasi, layer tidak lebih baik daripada head biasa. Kesalahan layer terkumpul pada
teks yang memuat negasi tentang orang lain, misalnya hanya 76% benar pada "지우는 안 갔는데, 민수는 갔어?" "응." Training
memang tidak pernah memuat dua kata negasi sekaligus.

Arti jawaban "응/아니" tanpa kalimat lanjutan disimpulkan dari Kim, Kim dan Nam (Lingua 310, 2024). Studi itu memakai
응 atau 아니 yang diikuti kalimat lengkap, jadi pembacaan ini adalah inferensi, bukan temuan mereka.

## Mengulang uji pertama

`python scripts/run_double_negation_test.py --device cuda`
