"""Inputs, targets and duplicate ambiguity for SummEval detection (Milestone 6E).

The feature matrix comes ONLY from the 6D table's allowlisted columns. Targets
come from the 6C cases (joined by ``case_id``) and are kept in a separate
Series; they never enter ``X``. Provenance (ids, split, hashes) is kept in
``meta`` for grouping, splitting and audits, never as model input.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.observability.summeval import integrity as OI
from src.observability.summeval.features import PROVENANCE_COLUMNS, RUNTIME_QUALITY_ALLOWLIST
from src.observability.summeval.run import TABLE_FILE, load_fault_run

CATEGORIES = ("information_omission", "contradiction", "irrelevant_insertion", "repetition", "truncation")
ORIGINAL = "none"


class DetectionInputError(RuntimeError):
    """An input (6D or 6C run) is missing, altered, inconsistent or failed its own audit."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Dataset:
    X: pd.DataFrame            # allowlisted runtime-quality features only
    meta: pd.DataFrame         # provenance (case_id, document_id, split, hashes, ...)
    dtype: pd.Series           # injected degradation type per row ("none" = original); TARGET SOURCE ONLY
    provenance: dict[str, Any]


def load_observability_run(obs_dir: Path) -> dict[str, Any]:
    obs_dir = Path(obs_dir)
    mpath = obs_dir / "manifest.json"
    if not mpath.exists():
        raise DetectionInputError(f"No 6D manifest at {mpath}. Run: python -m src.observability.summeval.run")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    expected = manifest.get("output_files_sha256") or {}
    bad = [f for f, h in expected.items() if not (obs_dir / f).exists() or _sha256_file(obs_dir / f) != h]
    if not expected or bad:
        raise DetectionInputError(f"6D files differ from their manifest: {bad or 'no hashes recorded'}")
    audit = json.loads((obs_dir / "integrity_audit.json").read_text(encoding="utf-8"))
    if audit.get("passed") is not True:
        raise DetectionInputError("the 6D integrity audit did not pass; refusing to use this run")
    return {"dir": obs_dir, "manifest": manifest, "manifest_sha256": _sha256_file(mpath)}


def load_dataset(obs_dir: Path) -> Dataset:
    obs = load_observability_run(obs_dir)
    fr_dir = Path(obs["manifest"]["inputs"]["fault_run_dir"])
    try:
        fr = load_fault_run(fr_dir)
    except Exception as e:  # noqa: BLE001
        raise DetectionInputError(f"6C run referenced by 6D is not valid: {e}") from e
    if fr["manifest_sha256"] != obs["manifest"]["inputs"]["fault_run_manifest_sha256"]:
        raise DetectionInputError("6C run manifest differs from the one the 6D run was built from")
    table = pd.read_csv(obs["dir"] / TABLE_FILE, keep_default_na=True, float_precision="round_trip")
    cols = OI.check_feature_columns(list(table.columns))
    if not cols["ok"]:
        raise DetectionInputError(f"6D table columns fail the allowlist audit: {cols['examples']}")
    labels = {c.case_id: c.degradation_type.value for c in fr["cases"]}
    if set(table["case_id"]) != set(labels):
        raise DetectionInputError("6D rows and 6C cases differ")
    table = table.sort_values("case_id", kind="mergesort").reset_index(drop=True)
    X = table[RUNTIME_QUALITY_ALLOWLIST].astype(float)
    meta = table[PROVENANCE_COLUMNS].copy()
    dtype = table["case_id"].map(labels).rename("injected_type")
    doc_split = fr["doc_split"]
    if not (meta["document_id"].map(doc_split) == meta["split"]).all():
        raise DetectionInputError("6D split differs from the 6C document split")
    return Dataset(X=X, meta=meta, dtype=dtype, provenance={
        "observability_run_dir": str(obs["dir"]), "observability_run_id": obs["manifest"].get("run_id"),
        "observability_manifest_sha256": obs["manifest_sha256"],
        "fault_run_dir": str(fr_dir), "fault_run_id": fr["manifest"].get("fault_run_id"),
        "fault_run_manifest_sha256": fr["manifest_sha256"],
        "fault_run_is_real_data": fr["manifest"].get("is_real_data"),
        "document_split": {k: len(v) for k, v in fr["split"]["document_ids"].items()},
        "excluded_transformations_not_in_data": len(fr["excluded"]),
    })


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Task:
    name: str
    kind: str              # primary | one_vs_original | one_vs_rest
    category: str | None   # degradation category for the secondary tasks

    def eligible(self, dtype: pd.Series) -> pd.Series:
        if self.kind == "one_vs_original":
            return dtype.isin([ORIGINAL, self.category])
        return pd.Series(True, index=dtype.index)

    def target(self, dtype: pd.Series) -> pd.Series:
        if self.kind == "primary":
            return (dtype != ORIGINAL).astype(int)
        return (dtype == self.category).astype(int)

    def describe(self) -> str:
        if self.kind == "primary":
            return "1 = any injected degradation, 0 = unmodified original (all cases)"
        if self.kind == "one_vs_original":
            return f"1 = {self.category}, 0 = unmodified original (other degradations not included)"
        return f"1 = {self.category}, 0 = originals AND all other degradations"


def all_tasks(categories=CATEGORIES, one_vs_rest: bool = True) -> list[Task]:
    tasks = [Task("primary_any_vs_original", "primary", None)]
    tasks += [Task(f"{c}_vs_original", "one_vs_original", c) for c in categories]
    if one_vs_rest:
        tasks += [Task(f"{c}_vs_rest", "one_vs_rest", c) for c in categories]
    return tasks


def composition(ds: Dataset) -> dict[str, Any]:
    out: dict[str, Any] = {"total": int(len(ds.dtype)), "by_split": {}, "by_type": {}}
    for s in ("train", "validation", "test"):
        m = ds.meta["split"] == s
        out["by_split"][s] = {"cases": int(m.sum()), "documents": int(ds.meta.loc[m, "document_id"].nunique()),
                              "by_type": {k: int(v) for k, v in ds.dtype[m].value_counts().sort_index().items()}}
    out["by_type"] = {k: int(v) for k, v in ds.dtype.value_counts().sort_index().items()}
    return out


# ---------------------------------------------------------------------------
# Duplicate / ambiguity analysis
# ---------------------------------------------------------------------------
def content_key(meta: pd.DataFrame) -> pd.Series:
    return meta["text_sha256"] + "|" + meta["source_sha256"].fillna("")


def ambiguous_mask(meta: pd.DataFrame, y: pd.Series, eligible: pd.Series) -> pd.Series:
    """Rows (among the eligible) whose identical text+article group contains both targets."""
    key = content_key(meta)[eligible]
    yy = y[eligible]
    n_targets = yy.groupby(key).transform("nunique")
    out = pd.Series(False, index=meta.index)
    out[eligible] = (n_targets > 1).to_numpy()
    return out


def duplicate_ambiguity(ds: Dataset, tasks: list[Task]) -> dict[str, Any]:
    key = content_key(ds.meta)
    sizes = key.map(key.value_counts())
    groups = ds.meta.assign(key=key, t=ds.dtype)[sizes > 1].groupby("key")
    label_mix = groups["t"].nunique()
    cross_split_text = ds.meta.groupby("text_sha256")["split"].nunique()
    cross_split_source = ds.meta.groupby("source_sha256")["split"].nunique()
    per_task = {}
    for t in tasks:
        el = t.eligible(ds.dtype)
        y = t.target(ds.dtype)
        amb = ambiguous_mask(ds.meta, y, el)
        k = key[amb]
        # in each conflicting group, the minority-target rows are misclassified by ANY detector
        unavoidable = 0
        for _, idx in k.groupby(k).groups.items():
            counts = y[idx].value_counts()
            unavoidable += int(counts.min())
        per_task[t.name] = {
            "eligible_rows": int(el.sum()),
            "conflicting_groups": int(k.nunique()), "rows_in_conflicting_groups": int(amb.sum()),
            "rows_by_split": {s: int((amb & (ds.meta["split"] == s)).sum()) for s in ("train", "validation", "test")},
            "unavoidable_errors_at_any_threshold": unavoidable,
        }
    examples = []
    for k_, g in groups:
        if g["t"].nunique() > 1 and len(examples) < 10:
            examples.append({"case_ids": sorted(g["case_id"]), "injected_types": sorted(g["t"].unique()),
                             "split": sorted(g["split"].unique())})
    return {
        "definition": "identical summary text (sha256) AND identical source article (sha256)",
        "identical_groups": int(groups.ngroups), "rows_in_identical_groups": int((sizes > 1).sum()),
        "groups_with_mixed_injected_types": int((label_mix > 1).sum()),
        "groups_original_and_degraded": int(groups["t"].apply(lambda s: (s == ORIGINAL).any() and (s != ORIGINAL).any()).sum()),
        "text_identical_across_splits": int((cross_split_text > 1).sum()),
        "source_article_across_splits": int((cross_split_source > 1).sum()),
        "per_task": per_task, "examples_mixed": examples,
        "note": "Identical text+article inputs receive identical feature vectors, so a detector cannot separate "
                "rows of a conflicting group; their minority-target rows are errors for every detector. "
                "Injection metadata is never used to resolve this. All rows stay in the primary evaluation.",
    }


def dedupe_mask(meta: pd.DataFrame, y: pd.Series, eligible: pd.Series) -> pd.Series:
    """Keep the first row (by case_id order) of each identical text+article+target group."""
    key = content_key(meta) + "|" + y.astype(str)
    first = ~key.duplicated(keep="first")
    return eligible & first


def split_masks(meta: pd.DataFrame) -> dict[str, np.ndarray]:
    return {s: (meta["split"] == s).to_numpy() for s in ("train", "validation", "test")}
