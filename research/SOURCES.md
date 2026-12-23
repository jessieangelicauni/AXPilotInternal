> Fokus aktif: classifier kecil pada Qwen asli beku dengan sensitivitas ukuran training; lihat docs/EMPIRICAL_STUDY.md. Audit gate/LoRA di bawah adalah histori.

> Fokus aktif sekarang adalah studi efisiensi empiris pada docs/EMPIRICAL_STUDY.md. Bagian gate dan perintah matriks lama di bawah adalah catatan eksperimen terdahulu; bukan protokol benchmark aktif.

# Rujukan dan batas kontribusi

Sumber model dan data dipin pada config. Rujukan ilmiah siap kompilasi ada di manuscript/references.tex; metadata ada di references.bib.

- System One: https://github.com/mpuig/system-one — inspirasi bounded decision interface.
- Xevn: https://github.com/Nhahan/Xevn — referensi keputusan bahasa Korea.
- Qwen3-0.6B: https://huggingface.co/Qwen/Qwen3-0.6B — backbone, config, tokenizer.
- Korean postverbal negation: https://doi.org/10.1016/j.jneuroling.2025.101259 — motivasi menguji posisi konteks, bukan bukti model harus mengikuti proses otak.
- Korean scope: https://doi.org/10.1016/j.lingua.2025.103998 — interpretasi bergantung konstruksi; gate bukan scope detector.
- ReFT: https://proceedings.neurips.cc/paper_files/paper/2024/hash/75008a0fba53bf13b0bb3b7bff986e0e-Abstract-Conference.html — prior representation adaptation.
- LLM2Vec: https://proceedings.colm.cc/paper_files/paper/2024/hash/4dffbba4a192e25be0b5f34bc76f4fcb-Abstract-Conference.html — prior bidirectional decoder representations.
- PyReFT operator source: https://github.com/stanfordnlp/pyreft/blob/main/pyreft/interventions.py — blob 03feb5ec231e7341085c6f0e2f56dae8353c4840 diperiksa. Atribusi dan lisensi ada di third_party.
- KLUE: https://huggingface.co/datasets/klue/klue
- KoBEST: https://huggingface.co/datasets/skt/kobest_v1
- Thunder: https://huggingface.co/datasets/thunder-research-group/SNU_Thunder-KoNUBench

Gating, low rank, mean context, dan hidden-state intervention sudah dikenal. Kandidat kontribusi adalah pengujian arah future dalam head keputusan beranggaran kecil. Pencarian yang dilakukan belum membuktikan first-ever novelty.

Landasan pembanding sederhana: Lin, Chen, Liu, dan Lin (ACL 2023), Linear Classifier: An Often-Forgotten Baseline for Text Classification, https://aclanthology.org/2023.acl-short.160/, DOI 10.18653/v1/2023.acl-short.160. Paper memakai bag-of-words; ini mendukung kebutuhan baseline sederhana, bukan bukti langsung untuk fitur Qwen Korea.
