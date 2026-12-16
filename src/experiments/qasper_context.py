"""Build the paper context for a QASPER question (full-text baseline, no retrieval).

Layout (always in this order)::

    Title: <title>
    Abstract:
    <abstract>

    Section: <section name>
    <paragraph>
    <paragraph>
    ...
    Figure and table captions:
    - <caption>

Truncation strategy ``head_paragraphs`` (simple and transparent)
-----------------------------------------------------------------
* Title and abstract are always kept, even if they alone exceed the budget.
* Sections and paragraphs are added in their original order; whole
  paragraphs only (never cut mid-paragraph).
* The first paragraph that does not fit, and everything after it (including
  figure captions), is left out. A visible marker states how many paragraphs
  were omitted, so the model is told that the paper is incomplete.
* The truncation marker itself is not counted against the budget.
* The budget is in *estimated* tokens (characters / ``chars_per_token``). The
  estimate is provider-independent and labelled as an estimate; real token
  counts come from the provider's usage metadata after the call.

Limitations: evidence located late in a long paper (e.g. results, appendix)
is lost when truncation happens; the chars/token ratio is a rough
approximation that differs between tokenizers and languages.

The dataset itself is never modified; only the prompt text is shortened.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.schemas import QasperFigure, QasperSection

TRUNCATION_STRATEGY = "head_paragraphs"
NO_SECTION_NAME = "(untitled section)"


@dataclass(frozen=True)
class ContextSettings:
    max_context_tokens: int | None = 16000   # None = no limit
    chars_per_token: float = 4.0
    include_figure_captions: bool = True

    def __post_init__(self) -> None:
        if self.max_context_tokens is not None and self.max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive or None")
        if self.chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")

    @property
    def estimate_method(self) -> str:
        return f"chars_div_{self.chars_per_token:g}"

    def estimate_tokens(self, text: str) -> int:
        return int(round(len(text) / self.chars_per_token))


@dataclass(frozen=True)
class PaperContext:
    text: str
    estimated_tokens: int
    sections_included: int
    total_sections: int
    paragraphs_included: int
    total_paragraphs: int
    captions_included: int
    total_captions: int
    truncated: bool
    full_text_available: bool


def build_paper_context(
    title: str | None,
    abstract: str | None,
    full_text: list[QasperSection] | None,
    figures: list[QasperFigure] | None,
    settings: ContextSettings,
) -> PaperContext:
    """Assemble the context string and describe what was (not) included."""
    sections = full_text or []
    captions = [f.caption for f in (figures or []) if f.caption] if settings.include_figure_captions else []
    total_paragraphs = sum(len(s.paragraphs) for s in sections)

    header = [f"Title: {title if title is not None else '(not available)'}", "Abstract:",
              abstract if abstract is not None else "(not available)"]
    if not sections:
        header.append("\n[The full text of this paper is not available in the dataset.]")
    parts: list[str] = ["\n".join(header)]
    budget_chars = (
        None if settings.max_context_tokens is None
        else settings.max_context_tokens * settings.chars_per_token
    )

    length = len(parts[0])  # running length of "\n\n".join(parts)

    def fits(extra: str) -> bool:
        return budget_chars is None or length + 2 + len(extra) <= budget_chars

    def add(block: str) -> None:
        nonlocal length
        parts.append(block)
        length += 2 + len(block)

    truncated = False
    paragraphs_included = sections_included = captions_included = 0
    for section in sections:
        heading = f"Section: {section.section_name or NO_SECTION_NAME}"
        heading_added = False
        for paragraph in section.paragraphs:
            block = paragraph if heading_added else f"{heading}\n{paragraph}"
            if not fits(block):
                truncated = True
                break
            add(block)
            paragraphs_included += 1
            if not heading_added:
                heading_added = True
                sections_included += 1
        if truncated:
            break
        if not section.paragraphs and fits(heading):
            add(heading)  # keep empty sections visible, as in the source
            sections_included += 1

    if captions and not truncated:
        block_lines = ["Figure and table captions:"]
        for cap in captions:
            candidate = "\n".join(block_lines + [f"- {cap}"])
            if not fits(candidate):
                truncated = True
                break
            block_lines.append(f"- {cap}")
            captions_included += 1
        if captions_included:
            add("\n".join(block_lines))

    if truncated:
        parts.append(
            f"[Context truncated: {total_paragraphs - paragraphs_included} of {total_paragraphs} "
            f"paragraphs and {len(captions) - captions_included} of {len(captions)} figure/table "
            "captions were omitted because of the context limit.]"
        )

    text = "\n\n".join(parts)
    return PaperContext(
        text=text,
        estimated_tokens=settings.estimate_tokens(text),
        sections_included=sections_included,
        total_sections=len(sections),
        paragraphs_included=paragraphs_included,
        total_paragraphs=total_paragraphs,
        captions_included=captions_included,
        total_captions=len(captions),
        truncated=truncated,
        full_text_available=bool(sections),
    )
