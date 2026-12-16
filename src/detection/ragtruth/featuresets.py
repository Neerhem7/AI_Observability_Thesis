"""Feature families for RAGTruth detection (Milestone 7C).

Every family is a subset of the exact Milestone 7B allowlist of ONE task
(``features_for_task(task)`` = common + task-specific). Other tasks' columns are
never used. Families:

* ``common``: the 34 common features.
* ``task_specific``: the task's own features only.
* ``full``: common + task-specific (the 7B task allowlist).
* ``full_minus_model_identifying``: full without the features 7B flagged as
  identifying the generator model within this task (rank eta^2 >= threshold, train, label-free).
* ``full_minus_task_identifying``: full without the common features 7B flagged as
  identifying the task.
* ``full_minus_input_only``: full without the features that depend only on the
  request/context (identical for the six responses of a source).

The flags are read from the verified 7B ``correlation_analysis.csv``; nothing
here looks at hallucination labels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.observability.ragtruth.features import (
    ALL_FEATURES,
    ALL_TASKS,
    COMMON_ALLOWLIST,
    REGISTRY,
    RUNTIME_QUALITY,
    TASK_ALLOWLISTS,
    features_for_task,
    forbidden_reason,
)

PRIMARY_FAMILIES = ("common", "task_specific", "full", "full_minus_model_identifying",
                    "full_minus_task_identifying", "full_minus_input_only")
SENSITIVITY_FAMILIES = ("common", "task_specific", "full")


class FeatureSetError(ValueError):
    pass


def validate_ragtruth_features(features: list[str]) -> None:
    """Allowlisted 7B runtime-quality features, no forbidden name, no duplicates, and task-specific
    features from at most ONE task (never a mixture of tasks)."""
    bad = [f for f in features if f not in ALL_FEATURES or forbidden_reason(f)
           or REGISTRY[f].category != RUNTIME_QUALITY]
    tasks = {t for t in ALL_TASKS for f in features if f in TASK_ALLOWLISTS[t]}
    if bad or not features or len(set(features)) != len(features) or len(tasks) > 1:
        raise FeatureSetError(f"invalid RAGTruth feature set (not allowlisted / forbidden / empty / duplicate / "
                              f"mixes tasks {sorted(tasks)}): {bad}")


def load_identification(obs_dir: Path) -> dict[str, Any]:
    c = pd.read_csv(Path(obs_dir) / "correlation_analysis.csv")
    flag = c["identification_flag"].eq(True) | c["identification_flag"].astype(str).eq("True")
    task_rows = c[(c["analysis"] == "identifies_task_eta2_ranks_train") & flag]
    model_rows = c[(c["analysis"] == "identifies_model_eta2_ranks_train") & flag]
    return {"task_identifying": sorted(task_rows["feature_a"].tolist(), key=ALL_FEATURES.index),
            "model_identifying": {t: sorted(model_rows.loc[model_rows["task_type"] == t, "feature_a"].tolist(),
                                            key=ALL_FEATURES.index) for t in ALL_TASKS},
            "eta2": {f"{r.task_type}|{r.analysis}|{r.feature_a}": r.eta2 for r in c[c["analysis"].str.startswith("identifies")].itertuples()}}


def build_families(task: str, ident: dict[str, Any], X_train: pd.DataFrame) -> dict[str, Any]:
    full = features_for_task(task)
    model_id, task_id = set(ident["model_identifying"][task]), set(ident["task_identifying"])
    input_only = {f for f in full if REGISTRY[f].input_only}
    fams = {
        "common": list(COMMON_ALLOWLIST),
        "task_specific": list(TASK_ALLOWLISTS[task]),
        "full": list(full),
        "full_minus_model_identifying": [f for f in full if f not in model_id],
        "full_minus_task_identifying": [f for f in full if f not in task_id],
        "full_minus_input_only": [f for f in full if f not in input_only],
    }
    for fs in fams.values():
        validate_ragtruth_features(fs)
        if not set(fs) <= set(full):
            raise FeatureSetError(f"{task}: family outside the task allowlist")
    unusable = {}
    for f in full:
        col = X_train[f]
        if col.notna().sum() == 0:
            unusable[f] = "no observed value in training data"
        elif col.dropna().nunique() <= 1:
            unusable[f] = ("constant in training data" if col.isna().sum() == 0
                           else "single observed value in training data (only its missingness varies)")
    return {"families": fams,
            "excluded": {"full_minus_model_identifying": sorted(model_id & set(full), key=full.index),
                         "full_minus_task_identifying": sorted(task_id & set(full), key=full.index),
                         "full_minus_input_only": sorted(input_only, key=full.index)},
            "unusable_in_train": unusable}
