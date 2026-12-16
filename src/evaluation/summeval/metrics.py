"""Automatic summary-quality metrics with a uniform interface.

Every metric is a ``MetricSpec`` with:
- what it measures
- its limitations
- its implementation and version
- the reference set it uses

Scores are computed per summary. A metric that is disabled, whose dependency is
missing, or that cannot be computed for an input yields ``None``, never a
substitute value.

Reference sets (each recorded per score as reference indices)
-------------------------------------------------------------
* ``orig``: reference 0 only, the original CNN/DailyMail reference (derived from
  the article highlights; see the 6A dataset report).
* ``multi11``: all 11 references. For ROUGE, the score is from the reference with
  the highest F-measure, per ROUGE type (``rouge_score.RougeScorer.score_multi``).
  For BERTScore, it is the maximum over references (``bert_score`` multi-reference mode).
* ``source``: the article text (reference-free source-overlap metrics).

None of these metrics measures factual correctness. Overlap with references or
with the source is a proxy at best: a faithful paraphrase can score low, and a
copied but misleading sentence can score high.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from dataclasses import asdict, dataclass, field
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Callable

logger = logging.getLogger(__name__)

ROUGE_TYPES = ("rouge1", "rouge2", "rougeL")
# Scores are rounded to this many decimals. Mathematically equal scores computed along
# different float paths (e.g. 0.3999999999999999 vs 0.4000000000000001) then tie in rank
# correlations, and CSV round-trips are exact. Far below any meaningful difference.
SCORE_DECIMALS = 10


def _r(v: float | None) -> float | None:
    return None if v is None else round(float(v), SCORE_DECIMALS)


def _pkg_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


@dataclass(frozen=True)
class MetricSpec:
    name: str
    family: str
    measures: str
    limitations: str
    implementation: str
    reference_set: str            # orig | multi11 | source
    higher_is_better: bool = True
    optional: bool = False        # model-dependent / expensive: off unless configured
    settings: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        return asdict(self)


ROUGE_DOC = {
    "rouge1": ("unigram overlap (content-word coverage) with the reference(s)",),
    "rouge2": ("bigram overlap with the reference(s); sensitive to phrasing",),
    "rougeL": ("longest common subsequence with the reference(s) (in-order overlap, "
               "no sentence splitting)",),
}
ROUGE_LIMITS = (
    "Lexical overlap only: it rewards copying reference wording and penalises valid "
    "paraphrases. It says nothing about factual consistency with the article. The "
    "references here are short (median 35 words), and 10 of the 11 were written by crowd "
    "workers. The rouge_score tokenizer lower-cases and drops punctuation, so tokenised "
    "or lower-cased system output is compared on equal terms."
)
SOURCE_LIMITS = (
    "Measures extractiveness, not correctness: a copied sentence can still be "
    "misleading in context, and a correct abstractive summary is penalised. Here "
    "this metric correlates with system type (extractive vs abstractive) by construction."
)
BERTSCORE_LIMITS = (
    "Contextual-embedding similarity to the reference(s). It depends on the model and "
    "layer, and is not calibrated across settings. It rewards semantic closeness to the "
    "references, not factual consistency with the article. Optional: it needs torch plus "
    "a model download."
)


def metric_specs(cfg: dict[str, Any]) -> list[MetricSpec]:
    """Specs of every metric the configuration enables (BERTScore only if enabled)."""
    rouge_v = _pkg_version("rouge-score")
    specs: list[MetricSpec] = []
    ref_sets = cfg.get("reference_sets", ["orig", "multi11"])
    stem = bool(cfg.get("rouge_use_stemmer", True))
    for ref in ref_sets:
        for t in ROUGE_TYPES:
            specs.append(MetricSpec(
                name=f"{t}_f_{ref}", family="rouge",
                measures=f"F-measure of {ROUGE_DOC[t][0]}",
                limitations=ROUGE_LIMITS,
                implementation=f"rouge-score {rouge_v} (Google reference re-implementation), "
                f"use_stemmer={stem}",
                reference_set=ref, settings={"rouge_type": t, "use_stemmer": stem},
            ))
    if cfg.get("source_overlap", True):
        specs += [
            MetricSpec(
                name="src_unigram_precision", family="source_overlap",
                measures="share of summary unigrams that occur in the article (reference-free)",
                limitations=SOURCE_LIMITS,
                implementation=f"rouge-score {rouge_v} tokenizer (no stemming) + set lookup",
                reference_set="source",
            ),
            MetricSpec(
                name="src_novel_bigram_rate", family="source_overlap",
                measures="share of summary bigrams NOT in the article (abstractiveness; "
                "See et al., 2017; Grusky et al., 2018)",
                limitations=SOURCE_LIMITS, higher_is_better=False,
                implementation=f"rouge-score {rouge_v} tokenizer (no stemming) + set lookup",
                reference_set="source",
            ),
        ]
    bs = cfg.get("bertscore") or {}
    if bs.get("enabled", False):
        for ref in ref_sets:
            specs.append(MetricSpec(
                name=f"bertscore_f_{ref}", family="bertscore",
                measures="F1 of greedy token matching with contextual embeddings vs reference(s)",
                limitations=BERTSCORE_LIMITS, optional=True,
                implementation=f"bert-score {_pkg_version('bert-score')} "
                f"model={bs.get('model_type', 'roberta-large')} "
                f"rescale_with_baseline={bool(bs.get('rescale_with_baseline', False))}",
                reference_set=ref,
                settings={k: bs.get(k) for k in ("model_type", "batch_size", "rescale_with_baseline")},
            ))
    return specs


def reference_indices(ref_set: str, n_refs: int) -> list[int]:
    if ref_set == "orig":
        return [0] if n_refs >= 1 else []
    if ref_set == "multi11":
        return list(range(n_refs))
    if ref_set == "source":
        return []
    raise ValueError(f"Unknown reference set {ref_set!r}")


# ---------------------------------------------------------------------------
# Implementations
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _scorer(use_stemmer: bool):
    from rouge_score import rouge_scorer  # optional import, checked at runtime

    return rouge_scorer.RougeScorer(list(ROUGE_TYPES), use_stemmer=use_stemmer)


def rouge_scores(summary: str, references: list[str], use_stemmer: bool = True) -> dict[str, dict[str, float]] | None:
    """ROUGE P/R/F per type. Multi-reference: best F-measure reference per type
    (``score_multi``). None when there is no usable reference or summary."""
    refs = [r for r in references if isinstance(r, str) and r.strip()]
    if not refs or not isinstance(summary, str) or not summary.strip():
        return None
    scorer = _scorer(use_stemmer)
    res = scorer.score(refs[0], summary) if len(refs) == 1 else scorer.score_multi(refs, summary)
    return {t: {"precision": _r(s.precision), "recall": _r(s.recall), "fmeasure": _r(s.fmeasure)}
            for t, s in res.items()}


def _tokens(text: str) -> list[str]:
    from rouge_score import tokenize

    return tokenize.tokenize(text, None)


def source_overlap(summary: str, source: str | None) -> dict[str, float | None]:
    if not source or not summary or not summary.strip():
        return {"src_unigram_precision": None, "src_novel_bigram_rate": None}
    s_tok, a_tok = _tokens(summary), _tokens(source)
    if not s_tok:
        return {"src_unigram_precision": None, "src_novel_bigram_rate": None}
    a_uni = set(a_tok)
    a_bi = set(zip(a_tok, a_tok[1:]))
    s_bi = list(zip(s_tok, s_tok[1:]))
    return {
        "src_unigram_precision": _r(sum(t in a_uni for t in s_tok) / len(s_tok)),
        "src_novel_bigram_rate": _r(sum(b not in a_bi for b in s_bi) / len(s_bi)) if s_bi else None,
    }


def bertscore_batch(cands: list[str], refs: list[list[str]], bs_cfg: dict[str, Any]) -> list[float | None]:
    """BERTScore F1 per candidate (max over its references). Raises ImportError if unavailable."""
    from bert_score import score  # noqa: WPS433 - optional dependency

    _, _, f = score(cands, refs, model_type=bs_cfg.get("model_type", "roberta-large"),
                    batch_size=int(bs_cfg.get("batch_size", 16)), lang="en",
                    rescale_with_baseline=bool(bs_cfg.get("rescale_with_baseline", False)),
                    verbose=False)
    return [_r(x) for x in f.tolist()]


def compute_scores(
    items: list[dict[str, Any]], specs: list[MetricSpec], bs_cfg: dict[str, Any] | None = None,
    bertscore_fn: Callable[..., list[float | None]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Score every item. ``items``: dicts with record_id, summary, references, source.

    Returns (rows, status). Each row has the metric values (None if not computable),
    ROUGE precision/recall components and the reference indices used per metric.
    ``status`` maps metric name -> "computed" or the reason it is missing.
    """
    status: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    rouge_specs = [s for s in specs if s.family == "rouge"]
    stem = rouge_specs[0].settings["use_stemmer"] if rouge_specs else True
    ref_sets = sorted({s.reference_set for s in rouge_specs})
    for it in items:
        row: dict[str, Any] = {"record_id": it["record_id"], "references_used": {}}
        for ref in ref_sets:
            idx = reference_indices(ref, len(it["references"]))
            sc = rouge_scores(it["summary"], [it["references"][i] for i in idx], stem)
            for t in ROUGE_TYPES:
                name = f"{t}_f_{ref}"
                if not any(s.name == name for s in rouge_specs):
                    continue
                row[name] = None if sc is None else sc[t]["fmeasure"]
                row[f"{t}_p_{ref}"] = None if sc is None else sc[t]["precision"]
                row[f"{t}_r_{ref}"] = None if sc is None else sc[t]["recall"]
                row["references_used"][name] = idx
        if any(s.family == "source_overlap" for s in specs):
            row.update(source_overlap(it["summary"], it.get("source")))
            row["references_used"]["src_unigram_precision"] = "source"
            row["references_used"]["src_novel_bigram_rate"] = "source"
        rows.append(row)
    for s in specs:
        if s.family != "bertscore":
            status[s.name] = "computed"

    for s in (s for s in specs if s.family == "bertscore"):
        fn = bertscore_fn or bertscore_batch
        try:
            cands, refs, pos = [], [], []
            for i, it in enumerate(items):
                idx = reference_indices(s.reference_set, len(it["references"]))
                rr = [it["references"][j] for j in idx if it["references"][j].strip()]
                if rr and it["summary"].strip():
                    cands.append(it["summary"]); refs.append(rr); pos.append(i)
                rows[i]["references_used"][s.name] = idx
            vals = fn(cands, refs, bs_cfg or {}) if cands else []
            for r in rows:
                r[s.name] = None
            for i, v in zip(pos, vals):
                rows[i][s.name] = _r(v)
            status[s.name] = "computed"
        except ImportError as exc:
            for r in rows:
                r[s.name] = None
            status[s.name] = f"not computed: optional dependency missing ({exc}); install the " \
                "'summeval-models' extra"
            logger.warning("BERTScore skipped: %s", exc)
    return rows, status
