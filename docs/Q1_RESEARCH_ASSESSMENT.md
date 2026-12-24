# Evaluasi arah riset untuk target jurnal Scopus Q1

Dokumen ini merekam eksperimen, hasil, dan alasan keputusan riset. Q1 adalah kuartil jurnal dalam kategori Scopus. Kesiapan manuskrip dinilai dari kontribusi yang bisa dibedakan dari studi terdahulu, manfaat yang terukur, dan kekuatan bukti. [Panduan Scopus](https://www.elsevier.support/scopus/answer/how-do-i-use-the-scopus-sources-feature)

## 1. Classifier linear dan adapter pada Qwen beku

Screening GPU menyelesaikan 24 kondisi pada SentiNeg dan KLUE-NLI, dengan dua fraksi latih dan tiga seed. Pada SentiNeg, akurasi seleksi linear dan adapter hampir sama. Pada 10% data latih, angkanya 90,83% dan 90,42%. Pada 100% data latih, angkanya 93,33% dan 93,17%. Adapter mempunyai log loss rata-rata lebih rendah pada kedua fraksi.

Pada KLUE-NLI dengan data penuh, linear mencapai 63,27% sedangkan adapter mencapai 37,61% pada ketiga seed. Audit checkpoint menunjukkan bahwa kontribusi adapter terhadap logit hampir nol dan akurasinya kembali ke readout awal Qwen. Uji ulang pada 10% data dan satu seed mengubah kesimpulan. Saat learning rate turun dari 0,001 ke 0,0001, adapter naik dari 39,65% ke 58,83%, sama dengan linear pada learning rate tersebut.

**Keputusan.** Selisih awal sensitif terhadap konfigurasi, dan perbandingan ini memakai split seleksi untuk memilih checkpoint. Implementasi adapter biasa serta berkas hasil adapter lokal telah dihapus sesuai keputusan proyek. Angka di atas mencatat eksperimen historis. Hasil linear dipertahankan. Runner benchmark lama memakai kontrol LoReFT yang tersisa.

## 2. Pengaruh sumber kalimat yang sama pada SentiNeg

Paper KoBEST menjelaskan bahwa contoh tes SentiNeg dibentuk dengan mengubah kalimat dari data latih. Pilot membandingkan dua kondisi linear dengan masing-masing 2.928 contoh latih dan distribusi label yang sama. Pada satu kondisi, 396 contoh diganti dengan kalimat asal tes yang memiliki label latih sepadan. Kedua kondisi dievaluasi pada 397 contoh tes publik yang sama. [Paper KoBEST](https://aclanthology.org/2022.coling-1.325/)

**Hasil dan keputusan.** Akurasi rata-rata keduanya 79,18%. Efek penyertaan sumber adalah −1,26, +1,01, dan +0,25 poin persentase untuk tiga seed. Arah berubah dan manfaat rata-rata nol. Arah riset ini dihentikan. Tes publik tersebut sudah dipakai untuk eksplorasi pertanyaan ini. [Hasil agregat](../research/results/sentineg_origin_pilot.json)

## 3. Transfer kalibrasi dari KLUE-NLI ke KorNLI

Ambang menentukan bagian contoh yang dijawab. Pilot satu backbone menunjukkan bahwa ambang yang ditetapkan pada KLUE menerima lebih banyak contoh KorNLI meskipun akurasi jawaban turun. Validasi berikutnya melatih atau memakai classifier linear pada fitur beku dari Qwen3-0.6B dan KLUE-RoBERTa. Masing-masing dataset menyumbang 600 contoh kalibrasi dan 750 contoh evaluasi yang terpisah. Sampel diseimbangkan per label dan memakai satu contoh per premis.

| Backbone | Cakupan KLUE → KorNLI | Akurasi jawaban KLUE → KorNLI |
|---|---:|---:|
| Qwen3-0.6B | 45,2% → 64,7% | 59,0% → 49,1% |
| KLUE-RoBERTa | 46,5% → 58,3% | 58,5% → 57,0% |

**Keputusan.** Perubahan cakupan terlihat pada kedua backbone, sementara penurunan akurasi jawaban RoBERTa masih tidak pasti. Kalibrasi ulang dengan label KorNLI mengembalikan cakupan mendekati 50%. Studi terdahulu sudah menguji transfer ambang dan variasi jumlah label target. Satu perpindahan dataset yang juga berbeda dalam sumber kalimat dan anotasi belum cukup untuk menjelaskan penyebabnya. [Validasi](../research/results/kornli_confidence_validation.json) · [Grafik](../research/results/kornli_risk_coverage.png) · [Studi terdahulu, §7.1](https://arxiv.org/html/2607.24562v1#S7.S1)

## 4. Versi premis literal dan alami

Pilot membuat 72 pasangan dari 24 skenario sintetis dalam enam keluarga. Hipotesis tetap sama pada setiap pasangan. Premis ditulis dalam gaya menyerupai terjemahan literal atau gaya yang dimaksudkan lebih alami. Model dan ambang dipertahankan.

- Qwen menjawab 66,7% contoh literal dan 43,1% contoh alami.
- RoBERTa menjawab 26,4% contoh literal dan 47,2% contoh alami.
- Pada cakupan yang sama sebesar 50%, akurasi Qwen turun dari 75,0% ke 63,9%, dan RoBERTa turun dari 58,3% ke 38,9%.

**Keputusan.** Arah perubahan cakupan berbeda antarbackbone, dan keluarga skenario tempat tinggal menyumbang banyak perubahan. Label yang dimaksudkan, kesetaraan makna, dan pemisahan gaya belum diperiksa penutur asli. Hasil ini dipertahankan sebagai eksplorasi. Konfirmasi memerlukan teks baru dari keluarga berbeda dan penilaian independen yang diselesaikan sebelum melihat prediksi model. [Hasil agregat](../research/results/korean_nli_style_pilot.json) · [Panduan penilai](../research/korean_nli_style/REVIEW.md)

## 5. Sinyal dari penghapusan dan penggantian premis

Metode menguji apakah keluaran model saat premis dihilangkan atau diganti membantu memeringkat prediksi yang benar. Prediksi NLI asli tetap sama. Pembanding utama menggunakan logit asli, label prediksi, dan panjang teks. Kedua model pemeringkat memakai 600 label sumber dan nol label target.

Evaluasi utama memakai 383 contoh LEAP-NLI dari 124 kasus, setelah membatasi panjang agar kedua backbone menerima teks utuh. Pembandingan dilakukan pada cakupan yang sama sebesar 50%. Interval bootstrap dikelompokkan menurut kasus.

| Backbone | Baseline logit asli | Dua intervensi premis | Selisih dan interval 95% |
|---|---:|---:|---:|
| Qwen3-0.6B | 50,26% | 53,93% | +3,66 pp [−1,01; +7,29] |
| KLUE-RoBERTa | 29,84% | 28,27% | −1,57 pp [−6,03; +2,72] |

**Keputusan.** Kedua interval mencakup nol, dan arah efek berbeda. Target yang ditetapkan sebelum pengukuran intervensi adalah kenaikan minimal lima poin dengan batas bawah interval positif pada kedua backbone. Metode juga memerlukan dua inferensi tambahan. Kandidat ini dihentikan sebagai metode utama. Literatur sudah menunjukkan bias hipotesis-saja dan metode inferensi kontrafaktual. [Hasil lengkap](../research/results/premise_selective.json) · [Runner](../research/premise_selective/run.py) · [Dataset LEAP](https://github.com/onspark/LEAP_NLI_v2.0) · [Studi kontrafaktual](https://aclanthology.org/2022.emnlp-main.777/)

## 6. Memori recurrent yang tidak bergantung pada pemisahan token

Gated DeltaNet meluruhkan memori pada setiap token. Kata Korea yang dipecah menjadi lebih banyak token karena itu mengalami peluruhan lebih banyak. Uji tanpa training memeriksa apakah hal ini benar-benar mengubah keputusan. Aturan lulus, contoh, dan seed dicatat di Git sebelum hasil dibaca. Uji memakai 600 contoh train resmi dari YNAT, KLUE-NLI, BoolQ, WiC, dan COPA, masing-masing dengan dua pemisahan ulang.

| Aturan | Syarat | Hasil dan interval 95% | Lulus |
|---|---|---|---|
| Hybrid lebih peka daripada attention saja | Rasio, batas bawah > 1 | 1,01 [0,79; 1,29] | Tidak |
| Memulihkan peluruhan asli per kata mengurangi kepekaan | Minimal 20% | 4,3% [2,8%; 5,8%] | Tidak |
| Koreksi pada kata yang salah tidak membantu | Selisih > 0 | +28,3 pp [22,7; 35,2] | Ya |

**Keputusan.** Arah ini dihentikan sebelum training. Peluruhan per token memang berpengaruh, tetapi hanya menjelaskan sekitar 4% perubahan jawaban. Batasnya: akurasi zero-shot kedua model rendah, sehingga perbandingan antarmodel lemah. Kesimpulan utama bertumpu pada koreksi di dalam model hybrid yang sama. [Penjelasan](WORD_MEMORY.md) · [Hasil agregat](../research/results/word_split_stop_test.json)

## Posisi untuk pengembangan berikutnya

Masalah yang sudah terukur adalah berubahnya cakupan dan keandalan prediksi ketika domain atau redaksi berubah. Kandidat yang belum diuji secara memadai adalah penggunaan bukti spesifik yang mendukung atau membantah hipotesis. Evaluasi yang dapat membedakan perubahan fakta dari perubahan redaksi akan menguji mekanisme tersebut secara langsung. Ukuran keberhasilan yang relevan adalah lebih sedikit jawaban salah pada cakupan dan jumlah label yang sama dibanding baseline terbaik, pada contoh baru dengan penilaian manusia.

Kode dan hasil agregat tersedia di repository. Data mentah, cache fitur, bobot model, checkpoint, dan prediksi per contoh tetap mengikuti aturan pengecualian Git. [Peta kode dan artefak](../research/results/README.md)
