"""Build directly readable numbered references from the checked metadata."""

import re
from pathlib import Path


# Reads one BibTeX value and keeps the brackets inside titles and names.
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


# Shortens the first names of an author to initials, as the IEEE style asks: "Jang, Hong-Jun" gives "H.-J. Jang".
def shorten_name(author):
    last_name, first_names = author.split(", ", 1)
    initials = []
    for name in first_names.split():
        initials.append("-".join(part[0] + "." for part in name.split("-")))
    return "~".join(initials) + "~" + last_name


# Joins the authors in IEEE style. A list of more than six authors is shortened to the first author and "et al.".
def join_authors(names):
    if len(names) > 6:
        return names[0] + r" \emph{et~al.}"
    if len(names) > 2:
        return ", ".join(names[:-1]) + ", and " + names[-1]
    return " and ".join(names)


# Writes the sources as a numbered list that LaTeX can read directly.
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
        names = [shorten_name(author) for author in item["author"].split(" and ")]
        venue = r"\emph{" + item.get("journal", item.get("booktitle", "")) + "}"
        if item.get("booktitle"):
            venue = "in " + venue
        title = item["title"]
        end = "''" if title.endswith("?") else ",''"
        parts = [join_authors(names) + ", " + chr(96) * 2 + title + end + " " + venue]
        details = [
            ("volume", "vol. "),
            ("number", "no. "),
            ("pages", "pp. "),
            ("year", ""),
            ("eid", "Art. no. "),
        ]
        if item.get("booktitle"):
            details = [("year", ""), ("pages", "pp. ")]
        for field, prefix in details:
            if item.get(field):
                value = item[field]
                if field == "year" and item.get("month"):
                    value = item["month"] + " " + value
                parts.append(prefix + value)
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
