"""SummEval inspection, statistics and validation checks.

Everything is computed from the raw file or the processed records passed in;
nothing is estimated. Means of ratings appear only as descriptive summaries in
the report; the processed data keeps every individual rating.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping

from src.data.dataset_statistics import _pct, distribution, markdown_table
from src.data.summeval_loader import RAW_REQUIRED_FIELDS, SYSTEM_DESCRIPTIONS
from src.data.summeval_preprocessing import ConversionResult
from src.schemas import SummEvalDocument, SummEvalSummaryRecord

GROUPS = ("expert", "crowd")


# ---------------------------------------------------------------------------
# Raw structure (inspect)
# ---------------------------------------------------------------------------
def _type_name(v: Any) -> str:
    return "null" if v is None else type(v).__name__


def inspect_raw(lines: Iterable[tuple[int, dict[str, Any] | None, str | None]]) -> dict[str, Any]:
    """Field names, value types and list lengths exactly as they appear in the raw file."""
    n, errors = 0, []
    field_types: dict[str, Counter] = defaultdict(Counter)
    list_lengths: dict[str, Counter] = defaultdict(Counter)
    nested_keys: dict[str, Counter] = defaultdict(Counter)
    nested_value_types: dict[str, Counter] = defaultdict(Counter)
    example: dict[str, Any] | None = None
    for line_no, row, error in lines:
        n += 1
        if error:
            errors.append({"line": line_no, "error": error})
            continue
        if example is None:
            example = row
        for k, v in row.items():
            field_types[k][_type_name(v)] += 1
            if isinstance(v, list):
                list_lengths[k][len(v)] += 1
                for item in v:
                    if isinstance(item, dict):
                        nested_keys[k][tuple(sorted(item))] += 1
                        for vv in item.values():
                            nested_value_types[k][_type_name(vv)] += 1
                    else:
                        nested_value_types[k][_type_name(item)] += 1
    def trunc(v: Any) -> Any:
        if isinstance(v, str):
            return v if len(v) <= 160 else v[:160] + " ..."
        if isinstance(v, list):
            return [trunc(x) for x in v[:3]] + (["..."] if len(v) > 3 else [])
        return v
    return {
        "lines": n,
        "parse_errors": errors,
        "fields": {
            k: {
                "present_in": sum(c.values()),
                "types": dict(c),
                "list_lengths": {str(L): m for L, m in sorted(list_lengths[k].items())} or None,
                "item_keys": {",".join(keys): m for keys, m in nested_keys[k].items()} or None,
                "item_value_types": dict(nested_value_types[k]) or None,
            }
            for k, c in sorted(field_types.items())
        },
        "required_fields": list(RAW_REQUIRED_FIELDS),
        "example_truncated": {k: trunc(v) for k, v in (example or {}).items()},
    }


def raw_structure_markdown(report: Mapping[str, Any], manifest: Mapping[str, Any]) -> str:
    ann = manifest.get("files", {}).get("model_annotations.aligned.jsonl", {})
    rows = [
        [k, v["present_in"], json.dumps(v["types"]), json.dumps(v["list_lengths"]) if v["list_lengths"] else "",
         "; ".join(v["item_keys"]) if v["item_keys"] else "",
         json.dumps(v["item_value_types"]) if v["item_value_types"] else ""]
        for k, v in report["fields"].items()
    ]
    lines = [
        "# SummEval raw structure",
        "",
        f"Source file: `model_annotations.aligned.jsonl` from {ann.get('url')}",
        f"Retrieved: {ann.get('retrieved_at')} · SHA-256 `{ann.get('sha256')}` · "
        f"MD5 (base64) `{ann.get('md5_base64')}`, published `{ann.get('md5_base64_expected')}`",
        "",
        f"Lines: {report['lines']} · parse errors: {len(report['parse_errors'])}",
        "",
        markdown_table(["field", "present in", "types", "list lengths", "item keys", "item value types"], rows),
        "",
        "One line = one system summary of one article. `expert_annotations` and "
        "`turker_annotations` are unnamed lists of rating objects (no annotator ids). "
        "`references` holds the article's reference summaries. Article text is not in the "
        "file; it comes from the CNN/DailyMail story at `filepath`.",
        "",
        "## Truncated first record",
        "",
        "```json",
        json.dumps(report["example_truncated"], indent=2, ensure_ascii=False),
        "```",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------
def describe(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    qs = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else [values[0]] * 3
    return {
        "n": len(values), "min": min(values), "p25": round(qs[0], 2), "median": round(qs[1], 2),
        "mean": round(statistics.fmean(values), 2), "p75": round(qs[2], 2), "max": max(values),
    }


def _words(text: str) -> int:
    return len(text.split())


def _annotations(r: SummEvalSummaryRecord, group: str):
    return r.expert_annotations if group == "expert" else r.crowd_annotations


def summarize_summeval(
    result: ConversionResult, dimensions: tuple[str, ...], rating_min: int, rating_max: int,
    context: Mapping[str, Any] | None = None, story_highlights: Mapping[str, list[str]] | None = None,
) -> dict[str, Any]:
    recs, docs = result.records, result.documents
    scale = list(range(rating_min, rating_max + 1))
    out: dict[str, Any] = {"context": dict(context or {})}

    # Counts
    systems = Counter(r.system_id for r in recs)
    out["counts"] = {
        "raw_lines": result.raw_lines,
        "summary_records": len(recs),
        "excluded_lines": len(result.exclusions),
        "exclusions_by_reason": result.exclusion_counts(),
        "documents": len(docs),
        "documents_with_text": sum(1 for d in docs if d.text),
        "systems": len(systems),
        "annotations": {g: sum(len(_annotations(r, g)) for r in recs) for g in GROUPS},
        "individual_ratings": {
            g: sum(len(a.ratings) for r in recs for a in _annotations(r, g)) for g in GROUPS
        },
        "reference_summaries": sum(len(d.references) for d in docs),
        "source_partitions": dict(Counter(r.source_partition for r in recs)),
        "news_sources_documents": dict(Counter(d.news_source for d in docs)),
        "news_sources_summaries": dict(Counter(
            {d.document_id: d.news_source for d in docs}.get(r.document_id, "unknown") for r in recs)),
        "summaries_per_document": dict(Counter(d.num_summaries for d in docs)),
        "references_per_document": dict(Counter(len(d.references) for d in docs)),
    }
    out["splits"] = (
        "SummEval has no train/validation/test split. All 100 articles come from the "
        "CNN/DailyMail test split (ids 'cnn-test-*' / 'dm-test-*'); this is recorded as "
        "source_partition."
    )

    # Annotators
    out["annotators"] = {
        g: {
            "per_summary": dict(Counter(len(_annotations(r, g)) for r in recs)),
            "annotator_ids_available": any(a.annotator_id for r in recs for a in _annotations(r, g)),
        }
        for g in GROUPS
    }
    out["annotators"]["note"] = (
        "The raw file gives no annotator identifiers, so the number of distinct annotators "
        "cannot be counted from the data. Fabbri et al. (2021) describe 3 expert annotators "
        "and 5 crowd-worker annotations per summary; the per-summary counts above are "
        "measured from the file."
    )

    # Rating distributions (individual ratings)
    dist: dict[str, Any] = {}
    for g in GROUPS:
        dist[g] = {}
        for d in dimensions:
            vals = [a.ratings.get(d) for r in recs for a in _annotations(r, g)]
            present = [v for v in vals if v is not None]
            dist[g][d] = {
                "distribution": distribution(vals, order=scale),
                "n": len(vals), "missing": len(vals) - len(present),
                "mean": round(statistics.fmean(present), 3) if present else None,
                "median": statistics.median(present) if present else None,
            }
    out["rating_distributions"] = dist

    # Per-system descriptive means (individual ratings pooled; not used as labels)
    per_sys: dict[str, Any] = {}
    for sid in sorted(systems, key=lambda s: (len(s), s)):
        per_sys[sid] = {"summaries": systems[sid], **SYSTEM_DESCRIPTIONS.get(sid, {})}
        for g in GROUPS:
            for d in dimensions:
                vals = [a.ratings.get(d) for r in recs if r.system_id == sid for a in _annotations(r, g)]
                vals = [v for v in vals if v is not None]
                per_sys[sid][f"{g}_{d}_mean"] = round(statistics.fmean(vals), 2) if vals else None
    out["systems"] = per_sys

    # Missing values
    out["missing_values"] = {
        "summary_empty": sum(1 for r in recs if not r.summary.strip()),
        "document_text_missing": sum(1 for d in docs if not d.text),
        "references_missing": sum(1 for d in docs if not d.references),
        "empty_reference_strings": sum(1 for d in docs for x in d.references if not x.strip()),
        "ratings_missing": {
            g: {d: dist[g][d]["missing"] for d in dimensions} for g in GROUPS
        },
        "summaries_without_expert_annotations": sum(1 for r in recs if not r.expert_annotations),
        "summaries_without_crowd_annotations": sum(1 for r in recs if not r.crowd_annotations),
    }

    # Duplicates
    key_counts = Counter(r.record_id for r in recs)
    within_doc = defaultdict(list)
    for r in recs:
        within_doc[(r.document_id, r.summary)].append(r.system_id)
    dup_groups = [
        {"document_id": doc, "systems": sorted(s, key=lambda x: (len(x), x))}
        for (doc, _), s in within_doc.items() if len(s) > 1
    ]
    text_counts = Counter(r.summary for r in recs)
    doc_text_counts = Counter(d.text_sha256 for d in docs if d.text_sha256)
    def identical(anns) -> bool:
        return len(anns) > 1 and len({json.dumps(a.ratings, sort_keys=True) for a in anns}) == 1
    out["duplicates"] = {
        "duplicate_record_keys_after_preprocessing": sum(v - 1 for v in key_counts.values() if v > 1),
        "excluded_as_duplicates": sum(
            1 for e in result.exclusions if e.reason.startswith(("exact_duplicate", "conflicting_duplicate"))),
        "identical_summary_text_within_document": {
            "groups": len(dup_groups),
            "extra_copies": sum(len(g["systems"]) - 1 for g in dup_groups),
            "system_pairs": dict(Counter(" = ".join(g["systems"]) for g in dup_groups).most_common()),
        },
        "identical_summary_text_overall_extra_copies": sum(v - 1 for v in text_counts.values() if v > 1),
        "duplicate_document_texts": sum(v - 1 for v in doc_text_counts.values() if v > 1),
        "policy": "Identical summaries from different systems are distinct system outputs with "
        "their own ratings: kept and reported, not removed.",
    }

    # Annotator consistency (descriptive; structural checks are in validate())
    cons: dict[str, Any] = {}
    for g in GROUPS:
        cons[g] = {
            "summaries_with_all_annotations_identical": sum(
                1 for r in recs if identical(_annotations(r, g))),
        }
        for d in dimensions:
            sds, ranges, agree = [], [], 0
            for r in recs:
                vals = [a.ratings.get(d) for a in _annotations(r, g) if a.ratings.get(d) is not None]
                if len(vals) < 2:
                    continue
                sds.append(statistics.pstdev(vals))
                ranges.append(max(vals) - min(vals))
                agree += len(set(vals)) == 1
            cons[g][d] = {
                "summaries": len(sds),
                "all_agree_pct": _pct(agree, len(sds)),
                "mean_within_summary_sd": round(statistics.fmean(sds), 3) if sds else None,
                "range_distribution": dict(sorted(Counter(ranges).items())),
            }
    out["annotator_consistency"] = cons

    # Lengths (whitespace tokens; characters)
    out["lengths"] = {
        "document_words": describe([_words(d.text) for d in docs if d.text]),
        "document_chars": describe([len(d.text) for d in docs if d.text]),
        "summary_words": describe([_words(r.summary) for r in recs]),
        "summary_chars": describe([len(r.summary) for r in recs]),
        "reference_words": describe([_words(x) for d in docs for x in d.references]),
        "summary_words_by_system": {
            sid: describe([_words(r.summary) for r in recs if r.system_id == sid])
            for sid in sorted(systems, key=lambda s: (len(s), s))
        },
        "unit": "whitespace-separated tokens (not model tokens)",
    }

    # References vs. CNN/DM highlights (provenance check of references[0])
    if story_highlights is not None:
        # Compare letters/digits only: the references re-punctuate the highlights
        # (e.g. a full stop moved inside a closing quote), which is not a content difference.
        norm = lambda s: "".join(ch for ch in s.lower() if ch.isalnum())  # noqa: E731
        first_matches = 0
        for d in docs:
            hl = story_highlights.get(d.document_id)
            if hl and d.references:
                joined = norm(" ".join(hl))
                ref0 = norm(d.references[0])
                first_matches += all(norm(h) in ref0 for h in hl) or ref0 == joined
        out["references_vs_highlights"] = {
            "documents_checked": sum(1 for d in docs if story_highlights.get(d.document_id)),
            "first_reference_contains_all_highlights": first_matches,
            "note": "Checks the README statement that each article has its original CNN/DM "
            "reference plus 10 crowd-written references (compared on letters and digits only, "
            "ignoring case, whitespace and punctuation).",
        }

    out["conversion_issues"] = result.issues
    return out


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def output_fingerprint(result: ConversionResult) -> str:
    h = hashlib.sha256()
    for r in result.records:
        h.update(r.model_dump_json().encode())
    for d in result.documents:
        h.update(d.model_dump_json().encode())
    for e in result.exclusions:
        h.update(e.model_dump_json().encode())
    return h.hexdigest()


def validate(
    result: ConversionResult, dimensions: tuple[str, ...], rating_min: int, rating_max: int,
    expected_annotators: Mapping[str, int], integrity: Mapping[str, Any] | None,
    rerun: ConversionResult | None = None, expected_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Pass/fail checks. Expected counts come from the official README (100 x 16 = 1600)."""
    recs, docs = result.records, result.documents
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: Any) -> None:
        checks.append({"check": name, "status": "pass" if ok else "fail", "detail": detail})

    exp = dict(expected_counts or {})
    if exp:
        got = {"summary_records": len(recs), "documents": len(docs),
               "systems": len({r.system_id for r in recs})}
        check("record_counts_match_documentation", all(got[k] == exp[k] for k in exp if k in got),
              {"expected": exp, "observed": got})
    check("all_raw_lines_accounted_for", result.raw_lines == len(recs) + len(result.exclusions),
          {"raw_lines": result.raw_lines, "records": len(recs), "excluded": len(result.exclusions)})
    check("required_fields_present",
          all(r.record_id and r.document_id and r.system_id and isinstance(r.summary, str) for r in recs)
          and all(d.story_filepath for d in docs),
          "id, model_id, decoded, filepath on every converted record")
    missing = sum(1 for r in recs for g in GROUPS for a in _annotations(r, g)
                  for d in dimensions if a.ratings.get(d) is None)
    check("no_missing_ratings", missing == 0, {"missing_individual_ratings": missing,
          "note": "missing ratings would be kept as null, never imputed"})
    out_of_range = sum(1 for r in recs for g in GROUPS for a in _annotations(r, g)
                       for v in a.ratings.values() if v is not None and not rating_min <= v <= rating_max)
    check("ratings_within_documented_scale", out_of_range == 0,
          {"scale": [rating_min, rating_max], "out_of_range": out_of_range})
    dims_ok = all(set(a.ratings) == set(dimensions) for r in recs for g in GROUPS for a in _annotations(r, g))
    check("every_annotation_has_all_dimensions", dims_ok, list(dimensions))
    for g in GROUPS:
        counts = Counter(len(_annotations(r, g)) for r in recs)
        check(f"{g}_annotators_per_summary_consistent", set(counts) == {expected_annotators[g]},
              {"expected": expected_annotators[g], "observed": dict(counts)})
    keys = Counter(r.record_id for r in recs)
    check("no_duplicate_record_keys", all(v == 1 for v in keys.values()),
          {"duplicates": sum(v - 1 for v in keys.values() if v > 1)})
    by_doc = Counter(r.document_id for r in recs)
    check("every_record_has_a_document", set(by_doc) == {d.document_id for d in docs},
          {"documents": len(docs)})
    check("every_document_has_text", all(d.text for d in docs),
          {"documents_without_text": sum(1 for d in docs if not d.text)})
    check("documents_have_equal_system_coverage", len(set(by_doc.values())) <= 1,
          {"summaries_per_document": dict(Counter(by_doc.values()))})
    if rerun is not None:
        a, b = output_fingerprint(result), output_fingerprint(rerun)
        check("preprocessing_reproducible", a == b, {"fingerprint": a})
    if integrity is not None:
        check("source_data_integrity", bool(integrity.get("ok")), integrity)
    return {
        "passed": all(c["status"] == "pass" for c in checks),
        "n_checks": len(checks),
        "n_failed": sum(c["status"] == "fail" for c in checks),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------
def summary_markdown(summary: Mapping[str, Any], validation: Mapping[str, Any] | None = None) -> str:
    c = summary["counts"]
    ctx = summary.get("context", {})
    L = [
        "# SummEval dataset report",
        "",
        f"Created: {ctx.get('created_at')} · source: {ctx.get('source_repo')} "
        f"(README at commit `{ctx.get('source_repo_commit')}`) · annotations SHA-256 "
        f"`{ctx.get('annotations_sha256')}`",
        "",
        "Real dataset (official SummEval annotations + original CNN/DailyMail stories). "
        "No mock data.",
        "",
        "## Counts",
        "",
        markdown_table(["quantity", "value"], [
            ["raw annotation lines", c["raw_lines"]],
            ["summary records (document × system)", c["summary_records"]],
            ["excluded lines", f"{c['excluded_lines']} {c['exclusions_by_reason'] or ''}"],
            ["documents (CNN/DailyMail articles)", c["documents"]],
            ["documents with paired article text", c["documents_with_text"]],
            ["systems", c["systems"]],
            ["expert annotations", c["annotations"]["expert"]],
            ["crowd annotations", c["annotations"]["crowd"]],
            ["individual expert ratings", c["individual_ratings"]["expert"]],
            ["individual crowd ratings", c["individual_ratings"]["crowd"]],
            ["reference summaries", c["reference_summaries"]],
            ["summaries per document", json.dumps(c["summaries_per_document"])],
            ["references per document", json.dumps(c["references_per_document"])],
            ["news source (documents)", json.dumps(c["news_sources_documents"])],
            ["news source (summaries)", json.dumps(c["news_sources_summaries"])],
        ]),
        "",
        "## Splits",
        "",
        summary["splits"] + f" Source partitions: {json.dumps(c['source_partitions'])}.",
        "",
        "## Annotators",
        "",
        markdown_table(["group", "annotations per summary", "annotator ids in data"], [
            [g, json.dumps(summary["annotators"][g]["per_summary"]),
             summary["annotators"][g]["annotator_ids_available"]] for g in GROUPS
        ]),
        "",
        summary["annotators"]["note"],
        "",
        "## Rating distributions (individual ratings, 1–5)",
        "",
    ]
    dist = summary["rating_distributions"]
    dims = list(next(iter(dist.values())))
    all_keys = sorted({k for g in dist.values() for d in g.values() for k in d["distribution"]},
                      key=lambda k: (k == "null", k))
    rows = []
    for g in GROUPS:
        for d in dims:
            e = dist[g][d]
            cells = [f"{e['distribution'].get(k, {'count': 0})['count']} "
                     f"({e['distribution'].get(k, {'pct': 0})['pct']}%)" for k in all_keys]
            rows.append([g, d, *cells, e["missing"], e["mean"], e["median"]])
    L += [markdown_table(["group", "dimension", *all_keys, "missing", "mean", "median"], rows), "",
          "Means/medians are descriptive only; processed data keeps every individual rating.", ""]

    L += ["## Systems", ""]
    sys_rows = [[sid, v.get("type", ""), v.get("name", ""), v["summaries"],
                 *[v.get(f"expert_{d}_mean") for d in dims]]
                for sid, v in summary["systems"].items()]
    L += [markdown_table(["system", "type", "name (official README)", "summaries",
                          *[f"expert {d} mean" for d in dims]], sys_rows), ""]

    mv = summary["missing_values"]
    L += ["## Missing values", "", markdown_table(["item", "missing"], [
        ["empty summary text", mv["summary_empty"]],
        ["document text", mv["document_text_missing"]],
        ["references (list)", mv["references_missing"]],
        ["empty reference strings", mv["empty_reference_strings"]],
        ["expert ratings", json.dumps(mv["ratings_missing"]["expert"])],
        ["crowd ratings", json.dumps(mv["ratings_missing"]["crowd"])],
        ["summaries without expert annotations", mv["summaries_without_expert_annotations"]],
        ["summaries without crowd annotations", mv["summaries_without_crowd_annotations"]],
    ]), ""]

    du = summary["duplicates"]
    it = du["identical_summary_text_within_document"]
    L += ["## Duplicates", "", markdown_table(["item", "value"], [
        ["duplicate (document, system) keys after preprocessing", du["duplicate_record_keys_after_preprocessing"]],
        ["lines excluded as duplicates", du["excluded_as_duplicates"]],
        ["groups of identical summaries (same document, different systems)", it["groups"]],
        ["extra copies in those groups", it["extra_copies"]],
        ["identical summary texts overall (extra copies)", du["identical_summary_text_overall_extra_copies"]],
        ["duplicate document texts", du["duplicate_document_texts"]],
    ]), "", "System pairs producing identical summaries: "
        + ", ".join(f"{k} ({v})" for k, v in it["system_pairs"].items()), "", du["policy"], ""]

    cons = summary["annotator_consistency"]
    L += ["## Annotator consistency (descriptive)", ""]
    rows = []
    for g in GROUPS:
        for d in dims:
            e = cons[g][d]
            rows.append([g, d, e["all_agree_pct"], e["mean_within_summary_sd"], json.dumps(e["range_distribution"])])
    L += [markdown_table(["group", "dimension", "all annotators agree (%)", "mean within-summary SD",
                          "range (max−min) distribution"], rows), "",
          f"Summaries where all annotations are identical on all four dimensions: expert "
          f"{cons['expert']['summaries_with_all_annotations_identical']}, crowd "
          f"{cons['crowd']['summaries_with_all_annotations_identical']} (of {c['summary_records']}).", ""]

    ln = summary["lengths"]
    L += ["## Lengths (" + ln["unit"] + ")", "", markdown_table(
        ["text", "n", "min", "p25", "median", "mean", "p75", "max"],
        [[k, *[ln[k].get(x) for x in ("n", "min", "p25", "median", "mean", "p75", "max")]]
         for k in ("document_words", "document_chars", "summary_words", "summary_chars", "reference_words")]),
        "", "Summary words by system:", "", markdown_table(
        ["system", "n", "min", "median", "mean", "max"],
        [[s, v["n"], v["min"], v["median"], v["mean"], v["max"]] for s, v in ln["summary_words_by_system"].items()]),
        ""]
    if "references_vs_highlights" in summary:
        rv = summary["references_vs_highlights"]
        L += ["## References vs. original highlights", "",
              f"First reference contains all story highlights: {rv['first_reference_contains_all_highlights']}"
              f" of {rv['documents_checked']} documents. {rv['note']}", ""]
    if summary["conversion_issues"]:
        L += ["## Conversion issues", ""] + [f"- {i}" for i in summary["conversion_issues"]] + [""]
    if validation is not None:
        L += ["## Validation", "", f"**{'PASSED' if validation['passed'] else 'FAILED'}** "
              f"({validation['n_checks'] - validation['n_failed']}/{validation['n_checks']} checks)", "",
              markdown_table(["check", "status"], [[x["check"], x["status"]] for x in validation["checks"]]), ""]
    return "\n".join(L)
