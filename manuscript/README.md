# The paper

| File | Content |
|---|---|
| `main.tex` | The text of the paper (IEEEtran, two columns) |
| `references.bib` | The sources |
| `references.tex` | The numbered reference list, made from `references.bib` |
| `main.pdf` | The finished paper |
| `overleaf_upload.zip` | The text and the references together, for Overleaf |

After a change:

    python tools/build_references.py
    python tools/check_manuscript.py

The second command checks citations, labels, brackets and the format. Then build `main.pdf` and the ZIP file again.
