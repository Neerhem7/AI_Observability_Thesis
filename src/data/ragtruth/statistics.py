"""RAGTruth inspection report, dataset statistics and Markdown rendering.

No detection performance is computed here (Milestone 7A is data only).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from src.data.ragtruth.loader import Line
from src.data.ragtruth.preprocessing import ConversionResult

# Official README (pinned commit), "Data Statistics" tables, copied verbatim.
OFFICIAL_README_STATS = {
    "by_task": {
        "Summarization(CNN/DM)": {"instances": 628, "responses": 3768, "hallucination_responses": 1165, "hallucination_spans": 1474},
        "Summarization(Recent News)": {"instances": 315, "responses": 1890, "hallucination_responses": 521, "hallucination_spans": 598},
        "Question Answering": {"instances": 989, "responses": 5934, "hallucination_responses": 1724, "hallucination_spans": 2927},
        "Data-to-text": {"instances": 1033, "responses": 6198, "hallucination_responses": 4254, "hallucination_spans": 9290},
        "Overall": {"instances": 2965, "responses": 17790, "hallucination_responses": 7664, "hallucination_spans": 14289},
    },
    "by_model": {
        "gpt-3.5-turbo-0613": {"hallucination_responses": 401, "hallucination_spans": 533},
        "gpt-4-0613": {"hallucination_responses": 406, "hallucination_spans": 485},
        "llama-2-7b-chat": {"hallucination_responses": 1832, "hallucination_spans": 3302},
        "llama-2-13b-chat": {"hallucination_responses": 1677, "hallucination_spans": 3799},
        "llama-2-70b-chat": {"hallucination_responses": 1395, "hallucination_spans": 2608},
        "mistral-7B-instruct": {"hallucination_responses": 1953, "hallucination_spans": 3562},
    },
    "note": "README model names (e.g. 'Llama-2-7B-chat') mapped to the ids used in response.jsonl.",
}
TASK_ROW = {("Summary", "CNN/DM"): "Summarization(CNN/DM)", ("Summary", "Recent News"): "Summarization(Recent News)",
            ("QA", "MARCO"): "Question Answering", ("Data2txt", "Yelp"): "Data-to-text"}


# ---------------------------------------------------------------------------
# Raw inspection
# ---------------------------------------------------------------------------
def _tname(v: Any) -> str:
    return "null" if v is None else type(v).__name__


def inspect_file(lines: list[Line], categorical: tuple[str, ...]) -> dict[str, Any]:
    keysets, types, cats = Counter(), defaultdict(Counter), defaultdict(Counter)
    errors = Counter()
    for _, row, err in lines:
        if err:
            errors[err.split(":")[0]] += 1
            continue
        keysets[",".join(sorted(row))] += 1
        for k, v in row.items():
            types[k][_tname(v)] += 1
            if k in categorical:
                cats[k][repr(v) if not isinstance(v, str) else v] += 1
    return {"lines": len(lines), "parse_errors": dict(errors), "key_sets": dict(keysets),
            "field_types": {k: dict(v) for k, v in types.items()},
            "categorical_values": {k: dict(v.most_common()) for k, v in cats.items()}}


def inspect_raw(source_lines: list[Line], response_lines: list[Line]) -> dict[str, Any]:
    rep = {"source_info.jsonl": inspect_file(source_lines, ("task_type", "source")),
           "response.jsonl": inspect_file(response_lines, ("split", "quality", "model", "temperature"))}
    label_keys, label_types, flag_vals = Counter(), defaultdict(Counter), defaultdict(Counter)
    for _, row, err in response_lines:
        if err or not isinstance(row.get("labels"), list):
            continue
        for lab in row["labels"]:
            if not isinstance(lab, dict):
                label_keys["<non-object>"] += 1
                continue
            label_keys[",".join(sorted(lab))] += 1
            for k, v in lab.items():
                label_types[k][_tname(v)] += 1
            for k in ("label_type", "due_to_null", "implicit_true"):
                flag_vals[k][repr(lab.get(k, "<absent>"))] += 1
    rep["response.jsonl"]["label_entry_key_sets"] = dict(label_keys)
    rep["response.jsonl"]["label_entry_field_types"] = {k: dict(v) for k, v in label_types.items()}
    rep["response.jsonl"]["label_entry_values"] = {k: dict(v.most_common()) for k, v in flag_vals.items()}
    info_shapes = defaultdict(Counter)
    for _, row, err in source_lines:
        if err:
            continue
        info = row.get("source_info")
        shape = "str" if isinstance(info, str) else ("dict:" + ",".join(sorted(info)) if isinstance(info, dict) else _tname(info))
        info_shapes[str(row.get("task_type"))][shape] += 1
    rep["source_info.jsonl"]["source_info_shape_by_task"] = {k: dict(v) for k, v in info_shapes.items()}
    return rep


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def describe(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    a = np.asarray(values, dtype=float)
    q = np.percentile(a, [5, 25, 50, 75, 95])
    r = lambda x: round(float(x), 2)  # noqa: E731
    return {"n": int(a.size), "mean": r(a.mean()), "std": r(a.std(ddof=0)), "min": r(a.min()),
            "p5": r(q[0]), "p25": r(q[1]), "median": r(q[2]), "p75": r(q[3]), "p95": r(q[4]), "max": r(a.max())}


def _words(s: str) -> int:
    return len(s.split())


def context_text(src: Any) -> str:
    """The grounding context as given to the generator (verbatim field, no reformatting)."""
    if src.task_type == "QA":
        return src.passages
    if src.task_type == "Summary":
        return src.article
    return json.dumps(src.structured_data, ensure_ascii=False)


def _rate(pos: int, n: int) -> float | None:
    return round(pos / n, 4) if n else None


def compute_statistics(res: ConversionResult) -> dict[str, Any]:
    R, S = res.responses, res.sources

    def tally(key) -> dict[str, Any]:
        g: dict[str, dict[str, int]] = defaultdict(lambda: Counter())
        for r in R:
            k = key(r)
            g[k]["responses"] += 1
            g[k]["positive"] += r.derived_hallucination is True
            g[k]["negative"] += r.derived_hallucination is False
            g[k]["undetermined"] += r.derived_hallucination is None
            g[k]["spans"] += len(r.spans)
            g[k]["positive_excluding_implicit_true"] += r.derived_hallucination_excluding_implicit_true is True
            g[k]["quality_good"] += r.quality == "good"
            g[k]["positive_among_quality_good"] += r.quality == "good" and r.derived_hallucination is True
        out = {}
        for k, v in sorted(g.items()):
            v = dict(v)
            v["hallucination_rate"] = _rate(v["positive"], v["positive"] + v["negative"])
            v["hallucination_rate_quality_good"] = _rate(v["positive_among_quality_good"], v["quality_good"])
            out[k] = v
        return out

    span_len_c, span_len_w = defaultdict(list), defaultdict(list)
    for r in R:
        for sp in r.spans:
            if sp.integrity.in_range:
                span_len_c[r.task_type].append(sp.end - sp.start)
                span_len_c["all"].append(sp.end - sp.start)
                span_len_w[r.task_type].append(_words(r.response[sp.start:sp.end]))
                span_len_w["all"].append(_words(r.response[sp.start:sp.end]))
    resp_c, resp_w, ctx_c, ctx_w, prm_c = (defaultdict(list) for _ in range(5))
    for r in R:
        for k in (r.task_type, "all"):
            resp_c[k].append(len(r.response))
            resp_w[k].append(_words(r.response))
    for s in S:
        ctx = context_text(s)
        for k in (s.task_type, "all"):
            ctx_c[k].append(len(ctx))
            ctx_w[k].append(_words(ctx))
            prm_c[k].append(len(s.prompt))

    label_types = Counter()
    label_by_task = defaultdict(Counter)
    label_by_model = defaultdict(Counter)
    flags = Counter()
    for r in R:
        for sp in r.spans:
            lt = sp.label_type if isinstance(sp.label_type, str) else repr(sp.label_type)
            label_types[lt] += 1
            label_by_task[r.task_type][lt] += 1
            label_by_model[r.model][lt] += 1
            flags[f"implicit_true={sp.implicit_true}"] += 1
            flags[f"due_to_null={sp.due_to_null}"] += 1
    spans_per_resp = defaultdict(Counter)
    for r in R:
        spans_per_resp[r.task_type][len(r.spans)] += 1
        spans_per_resp["all"][len(r.spans)] += 1
    resp_flags = Counter(f for r in R for f in r.integrity_flags)

    missing = {
        "response.temperature_null": sum(r.temperature is None for r in R),
        "response.response_blank": sum(not r.response.strip() for r in R),
        "span.meta_null": sum(sp.meta is None for r in R for sp in r.spans),
        "span.meta_blank": sum(isinstance(sp.meta, str) and not sp.meta.strip() for r in R for sp in r.spans),
        "span.implicit_true_null": sum(sp.implicit_true is None for r in R for sp in r.spans),
        "span.due_to_null_null": sum(sp.due_to_null is None for r in R for sp in r.spans),
        "source.prompt_blank": sum(not s.prompt.strip() for s in S),
        "source.context_blank": sum(not context_text(s).strip() for s in S),
        "source.split_undetermined": sum(s.split is None for s in S),
    }
    d2t_null_fields = Counter()
    for s in S:
        if s.task_type == "Data2txt":
            for k, v in s.structured_data.items():
                if v is None:
                    d2t_null_fields[k] += 1
    multi = sum(len(r.spans) > 1 for r in R)
    return {
        "counts": {
            "sources": len(S), "responses": len(R), "excluded_lines": len(res.exclusions),
            "raw_source_lines": res.source_lines, "raw_response_lines": res.response_lines,
            "spans": sum(len(r.spans) for r in R),
            "positive_responses": sum(r.derived_hallucination is True for r in R),
            "negative_responses": sum(r.derived_hallucination is False for r in R),
            "undetermined_responses": sum(r.derived_hallucination is None for r in R),
            "responses_with_multiple_spans": multi,
            "official_baseline_eligible_responses": sum(r.derived_official_baseline_eligible for r in R),
        },
        "sources_by_task": dict(Counter(s.task_type for s in S)),
        "sources_by_task_and_origin": {f"{t}/{o}": n for (t, o), n in sorted(Counter((s.task_type, s.source) for s in S).items())},
        "sources_by_split_and_task": {f"{sp}/{t}": n for (sp, t), n in sorted(Counter((str(s.split), s.task_type) for s in S).items())},
        "responses_by_split": tally(lambda r: r.split),
        "responses_by_task": tally(lambda r: r.task_type),
        "responses_by_task_origin": tally(lambda r: f"{r.task_type}/{r.source}"),
        "responses_by_model": tally(lambda r: r.model),
        "responses_by_split_and_task": tally(lambda r: f"{r.split}/{r.task_type}"),
        "responses_by_task_and_model": tally(lambda r: f"{r.task_type}/{r.model}"),
        "responses_by_quality": tally(lambda r: r.quality),
        "temperature_values": {str(k): v for k, v in sorted(Counter(r.temperature for r in R).items(), key=lambda kv: str(kv[0]))},
        "spans_by_label_type": dict(label_types.most_common()),
        "spans_by_task_and_label_type": {k: dict(v.most_common()) for k, v in sorted(label_by_task.items())},
        "spans_by_model_and_label_type": {k: dict(v.most_common()) for k, v in sorted(label_by_model.items())},
        "span_flag_values": dict(sorted(flags.items())),
        "spans_per_response": {k: {str(n): c for n, c in sorted(v.items())} for k, v in sorted(spans_per_resp.items())},
        "span_length_chars": {k: describe(v) for k, v in sorted(span_len_c.items())},
        "span_length_words": {k: describe(v) for k, v in sorted(span_len_w.items())},
        "response_length_chars": {k: describe(v) for k, v in sorted(resp_c.items())},
        "response_length_words": {k: describe(v) for k, v in sorted(resp_w.items())},
        "context_length_chars": {k: describe(v) for k, v in sorted(ctx_c.items())},
        "context_length_words": {k: describe(v) for k, v in sorted(ctx_w.items())},
        "prompt_length_chars": {k: describe(v) for k, v in sorted(prm_c.items())},
        "length_definitions": "chars = Unicode code points; words = whitespace-separated tokens. Context = QA "
        "passages string, Summary article, Data2txt structured data serialised with json.dumps (the prompt "
        "embeds a Python-dict rendering, so prompt length is reported separately). Paper Table 2 lengths use "
        "a different (unstated) unit and are not compared.",
        "missing_values": missing,
        "data2txt_null_valued_top_level_fields": dict(d2t_null_fields.most_common()),
        "response_integrity_flags": dict(resp_flags.most_common()),
        "derived_label_status": dict(Counter(r.derived_label_status for r in R)),
        "exclusions_by_reason": res.exclusion_counts(),
    }


def compare_with_official(res: ConversionResult) -> dict[str, Any]:
    """Recompute the README tables from the processed data and compare cell by cell."""
    rows: dict[str, Counter] = defaultdict(Counter)
    src_rows = Counter()
    for s in res.sources:
        name = TASK_ROW.get((s.task_type, s.source))
        if name:
            src_rows[name] += 1
    for r in res.responses:
        name = TASK_ROW.get((r.task_type, r.source), f"{r.task_type}/{r.source}")
        for key in (name, "Overall"):
            rows[key]["responses"] += 1
            rows[key]["hallucination_responses"] += r.derived_hallucination is True
            rows[key]["hallucination_spans"] += len(r.spans)
    src_rows["Overall"] = len(res.sources)
    by_task = {}
    for name, exp in OFFICIAL_README_STATS["by_task"].items():
        obs = {"instances": src_rows.get(name, 0), **{k: rows[name][k] for k in ("responses", "hallucination_responses", "hallucination_spans")}}
        by_task[name] = {"official": exp, "observed": obs, "matches": obs == exp}
    mrows: dict[str, Counter] = defaultdict(Counter)
    for r in res.responses:
        mrows[r.model]["hallucination_responses"] += r.derived_hallucination is True
        mrows[r.model]["hallucination_spans"] += len(r.spans)
    by_model = {}
    for name, exp in OFFICIAL_README_STATS["by_model"].items():
        obs = dict(mrows.get(name, Counter()))
        obs = {k: obs.get(k, 0) for k in exp}
        by_model[name] = {"official": exp, "observed": obs, "matches": obs == exp}
    all_ok = all(v["matches"] for v in by_task.values()) and all(v["matches"] for v in by_model.values())
    return {"by_task": by_task, "by_model": by_model, "all_match": all_ok,
            "rule_used": "hallucination response = derived_hallucination is True (>= 1 span); spans = all "
            "label entries including duplicates, all quality values included"}


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def _table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join("" if v is None else str(v) for v in row) + " |" for row in rows]
    return "\n".join(out)


def _fmt(d: dict[str, Any]) -> list[Any]:
    return [d.get("n"), d.get("mean"), d.get("median"), d.get("p95"), d.get("max")]


def inspection_markdown(rep: dict[str, Any], manifest: dict[str, Any]) -> str:
    L = ["# RAGTruth raw data inspection", "",
         f"Source: {manifest.get('source_repo')} @ {manifest.get('source_commit')} "
         f"(release {manifest.get('source_release_tag')})", ""]
    for fname, r in rep.items():
        L += [f"## {fname}", "", f"Lines: {r['lines']}; parse errors: {r['parse_errors'] or 'none'}", "",
              "Key sets: " + "; ".join(f"`{k}` x{v}" for k, v in r["key_sets"].items()), "",
              _table(["field", "types"], [[k, ", ".join(f"{t}: {n}" for t, n in v.items())] for k, v in r["field_types"].items()]), ""]
        for k, v in r.get("categorical_values", {}).items():
            L += [f"- **{k}**: " + ", ".join(f"{a} ({b})" for a, b in v.items())]
        for k in ("label_entry_key_sets", "label_entry_field_types", "label_entry_values", "source_info_shape_by_task"):
            if k in r:
                L += ["", f"**{k}**", "", "```", json.dumps(r[k], indent=1), "```"]
        L.append("")
    return "\n".join(L)


def statistics_markdown(st: dict[str, Any], official: dict[str, Any], splits: dict[str, Any],
                        spans: dict[str, Any]) -> str:
    c = st["counts"]
    L = ["# RAGTruth dataset statistics", "",
         f"Sources: **{c['sources']}**, responses: **{c['responses']}**, spans: **{c['spans']}**, "
         f"excluded raw lines: **{c['excluded_lines']}**.", "",
         f"Derived response labels: positive {c['positive_responses']}, negative {c['negative_responses']}, "
         f"undetermined {c['undetermined_responses']}; responses with >1 span: {c['responses_with_multiple_spans']}.", "",
         "## Reproduction of the official README statistics", "",
         "Cells: official / observed. Task rows: instances, responses, hallucinated responses, spans; "
         "model rows: hallucinated responses, spans.", "",
         _table(["row", "official", "observed", "match"],
                [[k, " / ".join(map(str, v["official"].values())), " / ".join(map(str, v["observed"].values())),
                  "yes" if v["matches"] else "NO"]
                 for k, v in list(official["by_task"].items()) + list(official["by_model"].items())]), ""]
    for title, key in (("By split", "responses_by_split"), ("By task", "responses_by_task"),
                       ("By task and origin", "responses_by_task_origin"), ("By model", "responses_by_model"),
                       ("By split and task", "responses_by_split_and_task"), ("By quality", "responses_by_quality")):
        L += [f"## Responses {title.lower()}", "",
              _table(["group", "responses", "positive", "negative", "rate", "spans", "pos. excl. implicit_true", "quality good", "rate (good only)"],
                     [[k, v["responses"], v["positive"], v["negative"], v["hallucination_rate"], v["spans"],
                       v["positive_excluding_implicit_true"], v["quality_good"], v["hallucination_rate_quality_good"]]
                      for k, v in st[key].items()]), ""]
    L += ["## Spans by label type", "", _table(["label_type", "spans"], [[k, v] for k, v in st["spans_by_label_type"].items()]), "",
          "## Spans by task and label type", "",
          _table(["task"] + list(st["spans_by_label_type"]),
                 [[t] + [v.get(lt, 0) for lt in st["spans_by_label_type"]] for t, v in st["spans_by_task_and_label_type"].items()]), "",
          "## Spans per response", "",
          _table(["group"] + [str(i) for i in range(0, 8)] + ["8+"],
                 [[g] + [v.get(str(i), 0) for i in range(0, 8)] + [sum(n for k2, n in v.items() if int(k2) >= 8)]
                  for g, v in st["spans_per_response"].items()]), ""]
    L += ["## Lengths", "", st["length_definitions"], ""]
    for key in ("span_length_chars", "span_length_words", "response_length_chars", "response_length_words",
                "context_length_chars", "context_length_words", "prompt_length_chars"):
        L += [f"**{key}**", "", _table(["group", "n", "mean", "median", "p95", "max"],
                                        [[g] + _fmt(d) for g, d in st[key].items()]), ""]
    L += ["## Missing values", "", _table(["field", "count"], [[k, v] for k, v in st["missing_values"].items()]), "",
          "Data2txt top-level fields with null values: " + json.dumps(st["data2txt_null_valued_top_level_fields"]), "",
          "## Response integrity flags", "", _table(["flag", "responses"], [[k, v] for k, v in st["response_integrity_flags"].items()]), "",
          "## Exclusions", "", json.dumps(st["exclusions_by_reason"]) if st["exclusions_by_reason"] else "None.", "",
          "## Span integrity (summary)", "",
          f"Convention: {spans['offset_convention']['base']}, end {spans['offset_convention']['end']}, "
          f"{spans['offset_convention']['unit']}; conventions matching all spans: "
          f"{spans['offset_convention']['evidence']['conventions_matching_all_spans']}.", "",
          _table(["check", "count"], [[k, v] for k, v in spans["counts"].items()]), "",
          "Overlap pairs: " + json.dumps(spans["overlap_pairs_by_kind"]) + "; duplicate pairs differ in: "
          + json.dumps(spans["duplicate_span_pairs_differ_in"]), "",
          "## Split integrity (summary)", "",
          _table(["split", "sources", "responses", "sources by task"],
                 [[k, v["sources"], v["responses"], v["sources_by_task"]] for k, v in splits["per_split"].items()]), "",
          f"Paper test design reproduced: {splits['paper_test_design']['matches']}. "
          f"Sources with mixed response splits: {len(splits['sources_with_mixed_response_splits'])}. "
          f"Near-duplicate source pairs: {splits['near_duplicate_sources']['pairs']} "
          f"(cross-split: {splits['near_duplicate_sources']['cross_split_pairs']}).", ""]
    L += ["## Cross-split content duplicates", "",
          _table(["key", "duplicate groups", "sources in groups", "cross-split groups"],
                 [[k, v["duplicate_groups"], v["sources_in_groups"], v["cross_split_groups"]]
                  for k, v in splits["content_duplicates_between_sources"].items()]), "",
          f"Identical responses: {splits['identical_responses']['duplicate_groups']} groups "
          f"({splits['identical_responses']['responses_in_groups']} responses; cross-split groups "
          f"{splits['identical_responses']['cross_split_groups']}; conflicting derived label "
          f"{splits['identical_responses']['groups_with_conflicting_derived_label']}).", ""]
    return "\n".join(L)
