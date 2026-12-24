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

## Berikutnya

Latih head biasa dan head pembatal negasi hanya pada kalimat dengan nol atau satu negasi, lalu uji pada negasi ganda.
Ukur balanced accuracy, karena selalu menjawab "ya" membuat semua negasi ganda tampak benar. Sertakan kalimat yang tidak
bisa dijawab dengan menghitung kata negasi. Jika head biasa sama baiknya, arah ini dihentikan.

Ulangi uji: `python scripts/run_double_negation_test.py --device cuda`
