# Pilot gaya penulisan pada NLI Korea

Draf sintetis berisi 24 skenario dalam enam keluarga. Setiap skenario memiliki dua versi premis dan tiga hipotesis tetap. Dua versi dimaksudkan untuk membandingkan gaya menyerupai terjemahan literal dengan gaya Korea yang lebih alami. Contoh belum mendapat penilaian penutur asli, dan versi literal bukan keluaran mesin penerjemah.

Model dan ambang tetap menggunakan hasil validasi KLUE sebelumnya. Kedua versi setiap skenario dipertahankan bersama. Semua pasangan dalam run ini bersifat eksploratif, termasuk contoh yang disimpan di partisi cache bernama calibration. Partisi cache itu tidak dipakai untuk menyesuaikan ambang. Interval dalam hasil hanya mendeskripsikan variasi di antara skenario draf dan tidak mewakili populasi teks Korea.

## Petunjuk penilai

- Buat satu salinan native_review_template.csv per penilai. Gunakan dua penutur asli yang bekerja secara independen. Berikan hanya lembar tersebut dan petunjuk ini agar penilai tidak melihat keluaran model atau label yang diharapkan.
- Untuk meaning_equivalent, nilai apakah kedua premis menyatakan fakta yang sama, termasuk pelaku, jumlah, waktu, eksklusivitas, dan negasi. Gunakan yes, no, atau unsure.
- Untuk label_a dan label_b, nilai masing-masing hipotesis terhadap premis yang sesuai. Gunakan entailment, neutral, contradiction, atau unsure. Isi same_nli_label berdasarkan kedua pilihan itu.
- Untuk more_natural, pilih A, B, tie, atau unsure. Catat frasa yang janggal atau pergeseran makna di notes.
- Gunakan review_key.json hanya setelah penilaian independen selesai. Adjudikasi perbedaan penilaian sebelum melihat prediksi model. Laporkan berapa pasangan yang lolos kesetaraan makna dan pemisahan gaya.
- Untuk konfirmasi, gunakan keluarga contoh atau dokumen baru. Bandingkan kesalahan pada cakupan yang sama serta perubahan persentase dijawab pada ambang tetap.
