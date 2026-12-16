"""Inputs, targets and the source-grouped split for RAGTruth detection (Milestone 7C).

* Features come ONLY from a verified Milestone 7B run table (allowlisted columns).
* Targets come ONLY from the verified Milestone 7A processed responses and are
  kept in a separate frame (``Dataset.labels``); they never enter ``Dataset.X``.
* Split: the official test sources are kept as they are. A validation split is
  drawn from the official TRAIN sources, by source group (sources with an
  identical context are one group), stratified by task and source corpus, seeded.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.ragtruth.labels import derive_response_labels
from src.observability.ragtruth import integrity as OI
from src.observability.ragtruth.features import ALL_FEATURES, ALL_TASKS
from src.observability.ragtruth.run import PROCESSED_FILES, TABLE_FILE

POSITIVE, NEGATIVE = "positive_annotated_span", "negative_no_annotated_span"
TARGETS = ("strict", "excluding_implicit_true")
META_COLUMNS = ["response_id", "source_id", "task_type", "source_corpus", "model", "temperature", "split",
                "response_sha256", "context_sha256"]
LABEL_COLUMNS = ["strict", "excluding_implicit_true", "label_status", "quality", "eligible_strict",
                 "eligible_excluding_implicit_true", "n_spans", "n_implicit_true_spans"]


class DetectionInputError(RuntimeError):
    """A 7A/7B input is missing, altered or inconsistent."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Dataset:
    X: pd.DataFrame          # 7B runtime-quality features only (59 columns, float)
    meta: pd.DataFrame       # provenance + "split7c" (train / validation / test); never features
    labels: pd.DataFrame     # targets and quality annotation; TARGET SOURCE ONLY, never features
    provenance: dict[str, Any] = field(default_factory=dict)
    split_manifest: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Verified inputs
# ---------------------------------------------------------------------------
def load_observability_run(obs_dir: Path) -> dict[str, Any]:
    obs_dir = Path(obs_dir)
    mpath = obs_dir / "manifest.json"
    if not mpath.exists():
        raise DetectionInputError(f"No 7B manifest at {mpath}. Run: python -m src.observability.ragtruth.run")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    expected = manifest.get("output_files_sha256") or {}
    bad = [f for f, h in expected.items() if not (obs_dir / f).exists() or sha256_file(obs_dir / f) != h]
    if not expected or bad:
        raise DetectionInputError(f"7B files differ from their manifest: {bad or 'no hashes recorded'}")
    audit = json.loads((obs_dir / "integrity_audit.json").read_text(encoding="utf-8"))
    if audit.get("passed") is not True:
        raise DetectionInputError("the 7B integrity audit did not pass; refusing to use this run")
    return {"dir": obs_dir, "manifest": manifest, "manifest_sha256": sha256_file(mpath), "audit": audit}


def verify_processed(processed_dir: Path, obs_manifest: dict[str, Any]) -> dict[str, Any]:
    """The processed 7A files must be byte-identical to those the 7B run was built from."""
    proc = Path(processed_dir)
    inputs = obs_manifest.get("inputs") or {}
    expected = inputs.get("processed_files_sha256") or {}
    bad = [f for f in PROCESSED_FILES if f not in expected or not (proc / f).exists()
           or sha256_file(proc / f) != expected[f]]
    mpath = proc / "preprocessing_manifest.json"
    if not mpath.exists() or sha256_file(mpath) != inputs.get("preprocessing_manifest_sha256"):
        bad.append("preprocessing_manifest.json")
    if bad:
        raise DetectionInputError(f"Processed RAGTruth files differ from the 7B run inputs: {bad}")
    return {"processed_files_sha256": {f: expected[f] for f in PROCESSED_FILES},
            "preprocessing_manifest_sha256": inputs.get("preprocessing_manifest_sha256"),
            "preprocessing_manifest": json.loads(mpath.read_text(encoding="utf-8"))}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
def derive_targets(record: dict[str, Any]) -> dict[str, Any]:
    """Response-level targets from a 7A processed response record.

    strict: >= 1 annotated hallucination span of a known type (implicit_true included).
    excluding_implicit_true: >= 1 span NOT marked implicit_true (implicit-only responses -> negative).
    A record with unknown/missing label information is NOT eligible (never silently negative).
    The values are recomputed from ``original_labels`` with the 7A rule and must agree with the
    stored ``derived_*`` fields; a disagreement makes the record ineligible.
    """
    labels = record.get("original_labels")
    status = record.get("derived_label_status")
    stored_strict = record.get("derived_hallucination")
    stored_alt = record.get("derived_hallucination_excluding_implicit_true")
    reasons = []
    if not isinstance(labels, list):
        recomputed = None
        reasons.append("labels missing or not a list")
    else:
        recomputed = derive_response_labels(labels)
        if (recomputed["derived_hallucination"] != stored_strict
                or recomputed["derived_hallucination_excluding_implicit_true"] != stored_alt
                or recomputed["derived_label_status"] != status):
            reasons.append("stored derived label disagrees with the 7A rule")
    if status not in (POSITIVE, NEGATIVE):
        reasons.append(f"label status {status!r}")
    if not isinstance(stored_strict, bool):
        reasons.append("strict label undetermined")
    ok = not reasons
    alt_ok = ok and isinstance(stored_alt, bool)
    n_impl = sum(1 for e in labels if isinstance(e, dict) and e.get("implicit_true") is True) if isinstance(labels, list) else None
    return {"strict": float(stored_strict) if ok else np.nan,
            "excluding_implicit_true": float(stored_alt) if alt_ok else np.nan,
            "label_status": status, "quality": record.get("quality"),
            "eligible_strict": ok, "eligible_excluding_implicit_true": alt_ok,
            "n_spans": len(labels) if isinstance(labels, list) else None, "n_implicit_true_spans": n_impl,
            "ineligible_reason": "; ".join(reasons) if reasons else None}


# ---------------------------------------------------------------------------
# Source-grouped split
# ---------------------------------------------------------------------------
def _stable_int(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:8], 16)


def make_split(meta: pd.DataFrame, seed: int, validation_fraction: float) -> tuple[pd.Series, dict[str, Any]]:
    """source_id -> train / validation / test. Official test sources stay test. Official train
    sources are grouped (identical context hash = one group, so exact duplicate contexts never
    straddle train/validation), stratified by (task, source corpus) and a seeded share of the
    groups in each stratum becomes validation."""
    src = (meta.groupby("source_id", sort=True)
               .agg(task_type=("task_type", "first"), source_corpus=("source_corpus", "first"),
                    split=("split", "first"), n_splits=("split", "nunique"), context=("context_sha256", "first"),
                    n_responses=("response_id", "size")))
    if (src["n_splits"] > 1).any():
        raise DetectionInputError("a source has responses in several official splits")
    src["group"] = src["context"].fillna("source:" + src.index.to_series())
    out = pd.Series("test", index=src.index, dtype=object)
    train = src[src["split"] == "train"]
    strata = {}
    for (task, corpus), g in train.groupby(["task_type", "source_corpus"], sort=True):
        groups = sorted(g["group"].unique())
        rng = np.random.default_rng([seed, _stable_int(f"{task}|{corpus}")])
        order = rng.permutation(len(groups))
        n_val = int(round(validation_fraction * len(groups)))
        val_groups = {groups[i] for i in order[:n_val]}
        strata[f"{task}|{corpus}"] = {"groups": len(groups), "validation_groups": n_val}
        out.loc[g.index] = np.where(g["group"].isin(val_groups), "validation", "train")
    # a context group shared by sources in different strata must not be split
    grp_splits = pd.DataFrame({"group": src["group"], "s": out}).groupby("group")["s"].nunique()
    if (grp_splits > 1).any():
        raise DetectionInputError("an identical-context group straddles splits")
    counts = {}
    for t in ALL_TASKS:
        st = src["task_type"] == t
        counts[t] = {s: {"sources": int((st & (out == s)).sum()),
                         "responses": int(src.loc[st & (out == s), "n_responses"].sum())}
                     for s in ("train", "validation", "test")}
    manifest = {
        "method": ("official test sources unchanged; validation = seeded random share of official-train source "
                   "groups (identical context hash = one group), stratified by task x source corpus; "
                   "numpy default_rng([seed, sha256(task|corpus)[:8]]) permutation of sorted group keys"),
        "seed": seed, "validation_fraction": validation_fraction, "strata": strata, "counts": counts,
        "source_ids": {s: sorted(out.index[out == s].tolist(), key=lambda x: (len(x), x))
                       for s in ("train", "validation", "test")},
    }
    return out, manifest


def duplicate_report(meta: pd.DataFrame, split: pd.Series, texts: dict[str, str] | None = None) -> dict[str, Any]:
    """Exact duplicates by text hash (no fuzzy matching here; 7A reports near-duplicates)."""
    m = meta.assign(split7c=meta["source_id"].map(split))
    pair = m["response_sha256"] + "|" + m["context_sha256"].fillna("")

    def groups(key, min_sources=1):
        g = m.groupby(key).agg(n=("response_id", "size"), sources=("source_id", "nunique"),
                               splits=("split7c", "nunique"), split_set=("split7c", lambda s: "/".join(sorted(set(s)))))
        g = g[(g["n"] > 1) & (g["sources"] >= min_sources)]
        return g

    gp = groups(pair)
    gt = groups(m["response_sha256"], 2)
    examples = []
    for h, g in gt.iterrows():
        rows = m[m["response_sha256"] == h]
        txt = (texts or {}).get(rows["response_id"].iloc[0])
        examples.append({"rows": int(g["n"]), "sources": int(g["sources"]), "split_set": g["split_set"],
                         "tasks": sorted(rows["task_type"].unique().tolist()),
                         "generators": rows["model"].value_counts().to_dict(),
                         "text_preview": None if txt is None else (txt[:120] + ("…" if len(txt) > 120 else ""))})
    src_ctx = m.drop_duplicates("source_id")
    gc = (src_ctx.groupby("context_sha256").agg(sources=("source_id", "nunique"),
                                                splits=("split7c", "nunique"),
                                                split_set=("split7c", lambda s: "/".join(sorted(set(s))))))
    gc = gc[gc["sources"] > 1]
    return {
        "identical_response_and_context": {"groups": int(len(gp)), "rows": int(gp["n"].sum()),
                                           "groups_across_sources": int((gp["sources"] > 1).sum()),
                                           "groups_crossing_splits": int((gp["splits"] > 1).sum()),
                                           "crossing_split_sets": gp.loc[gp["splits"] > 1, "split_set"].value_counts().to_dict()},
        "identical_response_text_different_sources": {"groups": int(len(gt)), "rows": int(gt["n"].sum()),
                                                      "groups_crossing_splits": int((gt["splits"] > 1).sum()),
                                                      "crossing_split_sets": gt.loc[gt["splits"] > 1, "split_set"].value_counts().to_dict(),
                                                      "examples": examples},
        "identical_context_different_sources": {"groups": int(len(gc)), "sources": int(gc["sources"].sum()),
                                                "groups_crossing_splits": int((gc["splits"] > 1).sum()),
                                                "crossing_split_sets": gc.loc[gc["splits"] > 1, "split_set"].value_counts().to_dict()},
        "note": "train/validation is drawn so identical contexts never straddle it; the official train/test "
                "boundary is fixed by RAGTruth and is reported, not changed.",
    }


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def load_dataset(obs_dir: Path, processed_dir: Path, seed: int, validation_fraction: float) -> Dataset:
    obs = load_observability_run(obs_dir)
    proc = verify_processed(processed_dir, obs["manifest"])
    table = pd.read_csv(obs["dir"] / TABLE_FILE, keep_default_na=True, float_precision="round_trip",
                        dtype={"response_id": str, "source_id": str})
    cols = OI.check_feature_columns(list(table.columns))
    if not cols["ok"]:
        raise DetectionInputError(f"7B table columns fail the allowlist audit: {cols['examples']}")
    responses = read_jsonl(Path(processed_dir) / "ragtruth_responses.jsonl")
    by_id = {r["response_id"]: r for r in responses}
    if set(by_id) != set(table["response_id"]) or len(by_id) != len(table):
        raise DetectionInputError("7B rows and 7A responses differ")
    for col in ("source_id", "task_type", "model", "split"):
        if not (table[col].astype(str).to_numpy() == np.array([str(by_id[r][col]) for r in table["response_id"]])).all():
            raise DetectionInputError(f"7B column {col} differs from the 7A responses")
    meta = table[META_COLUMNS].copy()
    X = table[ALL_FEATURES].astype(float)
    labels = pd.DataFrame([derive_targets(by_id[r]) for r in table["response_id"]], index=table.index)
    labels.insert(0, "response_id", table["response_id"].to_numpy())
    split, split_manifest = make_split(meta, seed, validation_fraction)
    meta["split7c"] = meta["source_id"].map(split)
    split_manifest["duplicates"] = duplicate_report(meta, split, {r: by_id[r]["response"] for r in table["response_id"]})
    exclusions = read_jsonl(Path(processed_dir) / "ragtruth_exclusions.jsonl")
    return Dataset(X=X, meta=meta, labels=labels, split_manifest=split_manifest, provenance={
        "observability_run_dir": str(obs["dir"]), "observability_run_id": obs["manifest"].get("run_id"),
        "observability_manifest_sha256": obs["manifest_sha256"],
        "observability_files_sha256": obs["manifest"].get("output_files_sha256"),
        "processed_dir": str(processed_dir), **{k: v for k, v in proc.items() if k != "preprocessing_manifest"},
        "preprocessing_pipeline_version": proc["preprocessing_manifest"].get("pipeline_version"),
        "label_rule_version": proc["preprocessing_manifest"].get("label_rule_version"),
        "raw_input_files_sha256": proc["preprocessing_manifest"].get("input_files_sha256"),
        "source_commit": proc["preprocessing_manifest"].get("source_commit"),
        "7a_exclusions": len(exclusions),
    })
