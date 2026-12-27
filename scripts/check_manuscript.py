"""Static manuscript checks; does not compile or validate research claims."""

import json
from pathlib import Path
import re
import shutil


# Memeriksa apakah karakter TeX benar-benar aktif, bukan karakter biasa yang didahului
# tanda escape.
def unescaped(text, index):
    count = 0
    index -= 1
    while index >= 0 and text[index] == "\\":
        count += 1
        index -= 1
    return count % 2 == 0


# Memeriksa keseimbangan kurung kurawal TeX agar kesalahan struktur dasar dapat
# ditemukan.
def check_braces(text):
    depth = 0
    for index, char in enumerate(text):
        if char not in "{}" or not unescaped(text, index):
            continue
        depth += 1 if char == "{" else -1
        if depth < 0:
            return False
    return depth == 0


# Memeriksa format dasar naskah, abstrak, keywords, dan referensi tanpa mengklaim telah
# mengompilasi PDF.
def main():
    root = Path(__file__).resolve().parents[1]
    tex = (root / "manuscript/main.tex").read_text(encoding="utf-8")
    bib = (root / "manuscript/references.bib").read_text(encoding="utf-8")
    tex = "\n".join(
        line for line in tex.splitlines() if not line.lstrip().startswith("%")
    )
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(
        1
    )
    abstract_text = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", "", abstract)
    abstract_text = re.sub(r"[{}]", "", abstract_text)
    words = re.findall(r"\b[\w]+(?:[-'][\w]+)*\b", abstract_text)
    keyword_text = re.search(
        r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", tex, re.S
    ).group(1)
    keywords = [
        value.strip().rstrip(".") for value in keyword_text.split(",") if value.strip()
    ]
    entries = re.findall(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", bib)
    keys = [key for _, key in entries]
    cited = {
        key.strip()
        for group in re.findall(r"\\cite\w*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex)
        for key in group.split(",")
    }
    ready = (root / "manuscript/references.tex").read_text(encoding="utf-8")
    reference_keys = re.findall(r"\\bibitem\{([^}]+)\}", ready)
    introduction = tex.split(r"\section{Introduction}", 1)[1].split(
        r"\section{Literature Review}", 1
    )[0]
    labels = re.findall(r"\\label\{([^}]+)\}", tex)
    refs = {
        label.strip()
        for group in re.findall(r"\\(?:[cC]ref|ref|eqref)\{([^}]+)\}", tex)
        for label in group.split(",")
    }
    stack = []
    environments_ok = True
    for match in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex):
        direction, name = match.groups()
        if direction == "begin":
            stack.append(name)
        elif not stack or stack.pop() != name:
            environments_ok = False
            break
    environments_ok = environments_ok and not stack
    missing_citations = sorted(cited - set(keys))
    missing_labels = sorted(refs - set(labels))
    checks = dict(
        ieee_two_column_journal=r"\documentclass[journal,twocolumn]{IEEEtran}" in tex,
        numbered_references=r"\input{references.tex}" in tex,
        reference_entries_complete=set(reference_keys) == cited,
        reference_entries_unique=len(reference_keys) == len(set(reference_keys)),
        introduction_without_subsections=r"\subsection" not in introduction,
        keywords_label=r"\renewcommand{\IEEEkeywordsname}{Keywords}" in tex,
        contributions_in_one_paragraph="1) The first" not in introduction,
        keywords_in_alphabetical_order=keywords == sorted(keywords, key=str.lower),
        abstract_in_five_parts=all(
            value in abstract
            for value in (
                "The problem is",
                "The research objective aims to",
                "The research method is",
                "The result is",
                "The conclusion is",
            )
        ),
        literature_review_without_subsections=r"\subsection"
        not in tex.split(r"\section{Literature Review}", 1)[1].split(r"\section", 1)[0],
        sections_as_asked=re.findall(r"\\section\{([^}]+)\}", tex)
        == [
            "Introduction",
            "Literature Review",
            "Methodology",
            "Results and Discussion",
            "Conclusion",
        ],
        conclusion_with_limitation_and_future_work=all(
            value in tex.split(r"\section{Conclusion}", 1)[1]
            for value in ("The limitation is", "Future work is")
        ),
        no_first_person=not re.search(r"\b(?:we|our|ours|us)\b", tex, re.I),
        no_manual_geometry=r"\usepackage[margin=" not in tex
        and "{geometry}" not in tex,
        narrative_abstract=not re.search(
            r"\\textbf\{(?:Background|Objective|Methods|Results):", abstract
        ),
        no_displayed_equations=not re.search(
            r"\\begin\{(?:equation\*?|align\*?|displaymath)\}|\\\[|\$\$", tex
        ),
        abstract_at_most_200_words=0 < len(words) <= 200,
        exactly_five_keywords=len(keywords) == 5,
        at_least_five_cited_journal_articles=sum(
            kind.lower() == "article" and key in cited for kind, key in entries
        )
        >= 5,
        no_duplicate_bibliography_keys=len(keys) == len(set(keys)),
        citations_resolved=not missing_citations and cited <= set(reference_keys),
        no_duplicate_labels=len(labels) == len(set(labels)),
        references_resolved=not missing_labels,
        tex_braces_balanced=check_braces(tex),
        bib_braces_balanced=check_braces(bib),
        environments_balanced=environments_ok,
        no_arxiv_or_mdpi_sources=not re.search(
            r"arxiv\.org|mdpi\.com|10\.3390/", bib, re.I
        ),
    )
    report = dict(
        static_checks_passed=all(checks.values()),
        checks=checks,
        abstract_words=len(words),
        keywords=keywords,
        journal_articles=sum(kind.lower() == "article" for kind, _ in entries),
        proceedings=sum(kind.lower() == "inproceedings" for kind, _ in entries),
        software_references=len(
            re.findall(r"howpublished\s*=\s*\{Software repository\}", bib, re.I)
        ),
        dataset_references=len(
            re.findall(
                r"howpublished\s*=\s*\{Official dataset distribution\}", bib, re.I
            )
        ),
        missing_citations=missing_citations,
        missing_labels=missing_labels,
        pending_markers=tex.count("\\pending{"),
        available_tex_tools={
            tool: shutil.which(tool)
            for tool in (
                "pdflatex",
                "lualatex",
                "xelatex",
                "latexmk",
                "tectonic",
                "bibtex",
            )
        },
        compiled_by_this_check=False,
        layout_verified_by_this_check=False,
        limitation="Static checks do not substitute for TeX compilation, source verification, or peer review.",
    )
    output = root / "artifacts/manuscript_check.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
