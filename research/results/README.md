# Hasil agregat dan reproduksi

[Evaluasi arah riset](../../docs/Q1_RESEARCH_ASSESSMENT.md) menjelaskan eksperimen dan keputusan untuk setiap kandidat. Berkas JSON di folder ini merupakan salinan hasil agregat dari run lokal. Identitas contoh dan prediksi per contoh tidak disertakan.

| Eksperimen | Kode dan artefak |
|---|---|
| Pilot sumber SentiNeg | [Hasil per seed](sentineg_origin_pilot.json) dan prosedur di laporan |
| Pilot transfer kalibrasi | [Pilot](../kornli_confidence/pilot.py) dan [hasil](kornli_confidence_pilot.json) |
| Validasi dua backbone | [Runner](../kornli_confidence/validate.py), [analisis](../kornli_confidence/analyze.py), [hasil](kornli_confidence_validation.json), [interval](kornli_fixed_threshold_intervals.json) dan [grafik](kornli_risk_coverage.png) |
| Pilot redaksi literal dan alami | [Runner](../korean_nli_style/pilot.py), [panduan penilai](../korean_nli_style/REVIEW.md), [hasil](korean_nli_style_pilot.json) dan [diagnostik](korean_nli_style_diagnostics.json) |
| Uji pemisahan token dan memori kata | [Runner](../../scripts/run_split_test.py), [aturan](../../configs/split_test.json), [penjelasan](../../docs/WORD_MEMORY.md) dan [hasil](word_split_stop_test.json) |
| Intervensi premis | [Runner dan prasyarat](../premise_selective/README.md) dan [hasil](premise_selective.json) |

Runner berasal dari eksperimen di workspace Windows dengan PyTorch CUDA. Beberapa runner mengandalkan data olahan, checkpoint linear, cache model, atau keluaran eksperimen sebelumnya di folder lokal yang diabaikan Git. Laporan dan hasil agregat bisa dibaca langsung setelah checkout. Reproduksi dari checkout bersih memerlukan penyiapan artefak tersebut. Runner kalibrasi memeriksa checksum TSV KorNLI yang dipatok. Runner intervensi premis mencatat checksum LEAP dan daftar contoh yang dievaluasi.
