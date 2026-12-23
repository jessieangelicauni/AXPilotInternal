# Naskah frozen-feature

Fokus aktif: original Qwen beku, classifier linear/adapter/LoReFT, fraksi train 10/25/50/100%, lima seed. Kontribusi empiris mengenai kompleksitas classifier dan sensitivitas ukuran training. LoRA hanya related work; tidak diuji dalam studi aktif.

Naskah IEEEtran dua kolom, Keywords, Introduction tanpa subbagian, dan tiga paragraf kontribusi. Hasil benchmark tetap pending. Subset training tidak dianggap pengurangan proporsional seluruh kebutuhan label karena selection/calibration tetap penuh. Tuning pada fraksi terkecil dan semua pilihan disegel sebelum test.

references.tex dibuat dari metadata references.bib oleh scripts/build_references.py. Referensi ACL 2023 tentang classifier linear ditambahkan dari metadata resmi. Upload overleaf_upload.zip dan pilih main.tex. Format dan implementasi lulus tes tidak menjamin penerimaan jurnal.

Subbagian preliminary screening menjelaskan dua head, dua fraksi, tiga seed, fixed learning rate, dan evaluasi selection saja. Tidak ada hasil screening data asli yang dimasukkan.
