# Skrip dan hasil uji singkat, 24 Desember 2026

Folder ini menyimpan skrip, aturan, dan angka dari uji setelah arah negasi ganda dihentikan, supaya uji yang sama tidak diulang.
Ringkasan dan alasan berhenti: [RIWAYAT_ARAH.md](../../docs/RIWAYAT_ARAH.md).

| Folder | Isi | Data yang diperlukan |
|---|---|---|
| `answer_pilot` | Arti 응/아니 setelah pertanyaan negatif | Kalimat buatan di dalam skrip; tidak sesuai aturan data sekarang |
| `assembly_answers` | Arti 예/아니 di risalah Majelis Nasional; `wf.py` menguji token akhir kata | [kr-hearings-data v10.3](https://github.com/kyusik-yang/kr-hearings-data), CC BY 4.0 |
| `negation_real_speech` | Layer negasi pada tanya jawab asli | Sama seperti di atas |
| `hanja_check` | Kata yang ejaannya sama tetapi Hanja-nya berbeda | Wikipedia Korea |
| `typo_repair` | Salah ketik huruf Korea | KoBEST COPA, CC BY-SA 4.0 |
| `speaker_relation` | Siapa atasan dalam percakapan | SCRIPTS, CC BY-NC-ND 4.0: hanya evaluasi, versi yang diubah tidak boleh dibagikan |
| `context_comment` | Komentar yang artinya bergantung pada konteks | KOCOH, tertulis CC BY-NC 4.0 di Hugging Face, belum ditetapkan di GitHub |
| `probability_readout` | Probabilitas bahasa Korea dan kalibrasinya | MMLU dan MMMLU, MIT |
| `word_merge` | Satu vektor per kata Korea | MMMLU, MIT |
| `quantization` | Bobot 3-bit dan 4-bit | MMLU dan MMMLU, MIT |
| `inside_model` | Mengganti dan mengoreksi memori di dalam model | MMLU dan MMMLU, MIT |

- `RULE*.md` ditulis sebelum uji dijalankan. `*.txt` berisi angka hasilnya.
- Ini skrip sekali pakai. Path `/tmp` di dalamnya berasal dari komputer cloud dan harus disesuaikan; belum dicoba di laptop.
- Teks dataset tidak disalin ke sini. Unduh dari sumbernya dan ikuti lisensinya.
- `assembly_answers/ka2.py` memerlukan `echo2.py`, yang tidak disertakan karena dibuat untuk dataset percakapan yang tidak boleh dibagikan.
