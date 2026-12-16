# M599 dissertation: *AI Observability for Reliable LLM Applications*

This is the LaTeX source for the dissertation. It lives separately from the experiment code and results, and nothing in this folder modifies them.

## Build

```bash
cd thesis
latexmk -pdf main.tex                 # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
python3 scripts/word_count.py          # main-chapter word count vs the 15,000–17,000 range
python3 scripts/word_count.py --check  # exits 1 if outside the range
```

The project needs a standard TeX Live distribution, or Overleaf, with natbib and BibTeX (`plainnat`). biblatex/biber is deliberately not required.

## Layout

| Path | Content |
|---|---|
| `main.tex` | Preamble: A4, 12 pt, 1.5 spacing, margins 3 / 2.5 cm, natbib author-year |
| `frontmatter/` | Title page, declaration, abstract, abbreviations. The title page fields are `\todo` until confirmed |
| `chapters/01–05` | The five assessed main chapters; only these are word-counted |
| `appendices/` | Supplementary technical material (not word-counted) |
| `references.bib` | Verified bibliography only. The verification log is `../docs/thesis/research/literature_verification.md` |
| `figures/`, `tables/` | Figures and stand-alone tables |
| `scripts/word_count.py` | Main-chapter word count |

## Word targets (main chapters)

| Chapter | Target | Weight |
|---|---|---|
| 1 Introduction | 2,400 | 15 % |
| 2 Literature Review | 3,200 | 20 % |
| 3 Methodology | 4,000 | 25 % |
| 4 Results and Discussion | 4,000 | 25 % |
| 5 Conclusion | 2,400 | 15 % |
| **Total** | **16,000** (allowed 15,000–17,000) | |

## Integrity rules for writing

1. **Results:** every reported number must match `../docs/thesis/THESIS_EVIDENCE_MASTER.md`.
2. **RQ3:** never claim that hybrid detection outperformed quality-only or operational-only detection. RQ3 is not empirically answered for the hybrid comparison.
3. **Metrics:** keep Answer-F1, Evidence-F1, retrieval F1 and classification F1 distinct.
4. **Data and annotation:**
   - Mock runs are never reported as results.
   - No retrieval pipeline was built.
   - SummEval degradation labels mean "transformed", not "worse".
   - Labels come from a single annotator; no κ was computed.
5. **Bibliography:** add entries to `references.bib` only after verifying them against the original source.

## Status (2026-12-16)

| Part | Status |
|---|---|
| Chapter 1 | Drafted |
| Chapters 2–5 | Section skeletons with word budgets and evidence pointers |
| Front matter | Placeholders (`\todo`) for the declaration, abstract and title-page details |
| University template | No official GISMA LaTeX template was found; confirm the layout and referencing style against the official guidance |
