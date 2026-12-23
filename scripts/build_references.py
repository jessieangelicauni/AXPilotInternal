"""Build directly readable numbered references from the checked metadata."""

import re
from pathlib import Path


# Membaca satu nilai BibTeX sambil menjaga kurung di dalam judul dan nama penulis.
def read_value(text, position):
    if text[position] != "{":
        raise ValueError("reference values must use braces")
    level = 1
    start = position + 1
    position += 1
    while level:
        if position >= len(text):
            raise ValueError("unfinished reference value")
        character = text[position]
        if character in "{}" and text[position - 1] != "\\":
            level += 1 if character == "{" else -1
        position += 1
    return text[start : position - 1], position


# Mengubah metadata publikasi menjadi entri referensi yang dapat dibaca langsung oleh LaTeX.
def build_references():
    root = Path(__file__).resolve().parents[1]
    metadata = (root / "manuscript/references.bib").read_text(encoding="utf-8")
    entries = {}
    for match in re.finditer(r"@\w+\{([^,\s]+),", metadata):
        fields = {}
        position = match.end()
        while position < len(metadata):
            field = re.match(r"\s*,?\s*(\w+)\s*=\s*", metadata[position:])
            if not field:
                break
            position += field.end()
            value, position = read_value(metadata, position)
            fields[field[1]] = value
        entries[match[1]] = fields
    main = (root / "manuscript/main.tex").read_text(encoding="utf-8")
    cited = []
    for match in re.finditer(r"\\cite\{([^}]+)\}", main):
        for key in match[1].split(","):
            if key not in cited:
                cited.append(key)
    lines = [r"\begin{thebibliography}{99}"]
    for key in cited:
        item = entries[key]
        authors = item["author"].split(" and ")
        names = []
        for author in authors[:3]:
            parts = author.split(", ", 1)
            names.append(" ".join(reversed(parts)))
        if len(authors) > 3:
            names.append(r"et~al.")
        parts = [", ".join(names)]
        if item.get("title"):
            parts.append(chr(96) * 2 + item["title"] + "''")
        venue = item.get("journal", item.get("booktitle", item.get("howpublished", "")))
        if venue:
            parts.append(r"\emph{" + venue + "}")
        for field, prefix in [
            ("volume", "vol. "),
            ("number", "no. "),
            ("pages", "pp. "),
            ("year", ""),
        ]:
            if item.get(field):
                parts.append(prefix + item[field])
        if item.get("doi"):
            parts.append(
                r"doi: \href{https://doi.org/"
                + item["doi"]
                + r"}{\nolinkurl{"
                + item["doi"]
                + "}}"
            )
        if item.get("url"):
            parts.append(r"\url{" + item["url"] + "}")
        if item.get("note"):
            parts.append(item["note"])
        lines.extend([r"\bibitem{" + key + "}", ", ".join(parts) + "."])
    lines.append(r"\end{thebibliography}")
    (root / "manuscript/references.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"Built {len(cited)} numbered references in references.tex")


if __name__ == "__main__":
    build_references()
