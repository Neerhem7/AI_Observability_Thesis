#!/usr/bin/env python3
"""Word count for the five MAIN dissertation chapters only (M599 requirement).

Counts running prose in chapters/01-05. Excluded, per the requirement that front
matter, references, appendices, tables and figures do not substitute for chapter
words:
  * LaTeX comments, the preamble, front matter, appendices and the bibliography;
  * table, tabular, figure, equation and align environments (incl. captions inside them);
  * citation, reference and label commands (\\cite..., \\ref, \\cref, \\label, ...);
  * TODO markers.
Headings (\\chapter, \\section, ...) are reported separately and are NOT included in the
main total unless --include-headings is given.

Usage:
    python3 scripts/word_count.py              # table + total, exit 0
    python3 scripts/word_count.py --check      # exit 1 if total outside 15,000-17,000
    python3 scripts/word_count.py --json       # machine-readable
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHAPTERS = [
    ("01_introduction.tex", "Introduction", 2400, 0.15),
    ("02_literature_review.tex", "Literature Review", 3200, 0.20),
    ("03_methodology.tex", "Methodology", 4000, 0.25),
    ("04_results_discussion.tex", "Results and Discussion", 4000, 0.25),
    ("05_conclusion.tex", "Conclusion", 2400, 0.15),
]
TARGET, LOW, HIGH = 16000, 15000, 17000

SKIP_ENVS = ("table", "table*", "tabular", "tabularx", "figure", "figure*", "equation",
             "equation*", "align", "align*", "threeparttable", "verbatim", "lstlisting")
DROP_WITH_ARG = ("cite", "citep", "citet", "citealp", "citeauthor", "citeyear", "ref", "cref",
                 "Cref", "autoref", "eqref", "label", "todo", "url", "input", "include",
                 "includegraphics", "vspace", "hspace", "addcontentsline", "setlength", "bibliography",
                 "bibliographystyle")
HEADING = re.compile(r"\\(chapter|section|subsection|subsubsection|paragraph)\*?\{([^{}]*)\}")


def strip(tex: str) -> tuple[str, str]:
    tex = re.sub(r"(?<!\\)%.*", "", tex)                                   # comments
    for env in SKIP_ENVS:
        e = re.escape(env)
        tex = re.sub(rf"\\begin\{{{e}\}}.*?\\end\{{{e}\}}", " ", tex, flags=re.S)
    headings = " ".join(m.group(2) for m in HEADING.finditer(tex))
    tex = HEADING.sub(" ", tex)
    for cmd in DROP_WITH_ARG:                                              # \cmd[opt]{arg}
        tex = re.sub(rf"\\{cmd}\*?(\[[^\]]*\])*\{{[^{{}}]*\}}", " ", tex)
    tex = re.sub(r"\\begin\{[^}]*\}(\[[^\]]*\])?|\\end\{[^}]*\}", " ", tex)
    tex = re.sub(r"\\item\[([^\]]*)\]", r" \1 ", tex)                      # keep item labels
    tex = re.sub(r"\\[a-zA-Z@]+\*?", " ", tex)                             # remaining commands
    tex = re.sub(r"\\.", " ", tex)                                         # escaped chars
    tex = tex.replace("{", " ").replace("}", " ").replace("~", " ")
    return tex, headings


def count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’\-.,]*", text))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--include-headings", action="store_true")
    a = ap.parse_args()
    rows, total = [], 0
    for fname, title, target, weight in CHAPTERS:
        p = ROOT / "chapters" / fname
        body, heads = strip(p.read_text(encoding="utf-8")) if p.exists() else ("", "")
        n = count_words(body) + (count_words(heads) if a.include_headings else 0)
        total += n
        rows.append({"chapter": title, "file": fname, "words": n, "target": target,
                     "weight": weight, "heading_words": count_words(heads)})
    status = "within range" if LOW <= total <= HIGH else ("below range" if total < LOW else "above range")
    if a.json:
        print(json.dumps({"chapters": rows, "total": total, "target": TARGET, "range": [LOW, HIGH],
                          "status": status}, indent=2))
    else:
        print(f"{'Chapter':<26}{'Words':>8}{'Target':>8}{'Diff':>8}{'Weight':>8}")
        for r in rows:
            print(f"{r['chapter']:<26}{r['words']:>8}{r['target']:>8}{r['words'] - r['target']:>+8}"
                  f"{int(r['weight'] * 100):>7}%")
        print("-" * 58)
        print(f"{'TOTAL (main chapters)':<26}{total:>8}{TARGET:>8}{total - TARGET:>+8}")
        print(f"Required range {LOW:,}-{HIGH:,}: {status}. "
              f"Headings {'included' if a.include_headings else 'excluded'}; tables, figures, "
              "citations, front matter, references and appendices excluded.")
    return 1 if (a.check and status != "within range") else 0


if __name__ == "__main__":
    sys.exit(main())
