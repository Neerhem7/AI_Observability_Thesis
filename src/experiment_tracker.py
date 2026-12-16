"""Lightweight, file-based experiment tracking.

Each experiment run gets its own directory::

    data/experimental/<experiment_id>/
        metadata.json          # ExperimentMetadata
        observability.jsonl    # one ObservabilityRecord per application call
        evaluation.jsonl       # one EvaluationResult per metric value

JSONL is append-friendly (safe for long runs that may be interrupted) and
loads straight into pandas. CSV export is provided for tables/analysis.
"""

from __future__ import annotations

import json
import logging
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence, TypeVar

import pandas as pd
from pydantic import BaseModel

from src.config import PROJECT_ROOT, get_output_dirs
from src.schemas import EvaluationResult, ExperimentMetadata, ObservabilityRecord

logger = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)


# ---------------------------------------------------------------------------
# Identifiers and provenance
# ---------------------------------------------------------------------------
def generate_experiment_id(prefix: str = "exp") -> str:
    """Return a unique, sortable ID such as ``qasper_20261124T153000Z_1a2b3c``.

    The timestamp makes IDs sort chronologically; the random suffix avoids
    collisions between runs started in the same second.
    """
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{ts}_{uuid.uuid4().hex[:6]}"


def get_git_commit(repo_dir: Path = PROJECT_ROOT) -> str | None:
    """Current git commit hash, or None if unavailable (no repo / no commits)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir, capture_output=True, text=True, check=True, timeout=5,
        )
        return out.stdout.strip() or None
    except (subprocess.SubprocessError, FileNotFoundError):
        return None


# ---------------------------------------------------------------------------
# Generic file I/O
# ---------------------------------------------------------------------------
def save_json(data: BaseModel | dict[str, Any], path: Path) -> Path:
    """Write a Pydantic model or dict as pretty JSON, creating parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = data.model_dump(mode="json") if isinstance(data, BaseModel) else data
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def append_jsonl(records: Iterable[BaseModel | dict[str, Any]], path: Path) -> int:
    """Append records to a JSONL file (one JSON object per line). Returns count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a", encoding="utf-8") as f:
        for r in records:
            payload = r.model_dump(mode="json") if isinstance(r, BaseModel) else r
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path, model: type[M] | None = None) -> list[M] | list[dict[str, Any]]:
    """Read a JSONL file; if ``model`` is given, validate each line into it."""
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [model.model_validate(r) for r in rows] if model else rows


def records_to_dataframe(records: Sequence[BaseModel]) -> pd.DataFrame:
    """Flatten Pydantic records into a DataFrame (nested dicts become dotted columns)."""
    return pd.json_normalize([r.model_dump(mode="json") for r in records])


def save_records_csv(records: Sequence[BaseModel], path: Path) -> Path:
    """Save records as CSV (nested fields flattened), creating parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records_to_dataframe(records).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Experiment tracker
# ---------------------------------------------------------------------------
class ExperimentTracker:
    """Persists metadata, observability records and evaluation results for one run."""

    METADATA_FILE = "metadata.json"
    OBSERVABILITY_FILE = "observability.jsonl"
    EVALUATION_FILE = "evaluation.jsonl"

    def __init__(self, metadata: ExperimentMetadata, experiments_dir: Path) -> None:
        self.metadata = metadata
        self.run_dir = Path(experiments_dir) / metadata.experiment_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_config(cls, metadata: ExperimentMetadata, config: dict[str, Any]) -> "ExperimentTracker":
        return cls(metadata, get_output_dirs(config)["experiments_dir"])

    @property
    def observability_path(self) -> Path:
        return self.run_dir / self.OBSERVABILITY_FILE

    @property
    def evaluation_path(self) -> Path:
        return self.run_dir / self.EVALUATION_FILE

    def save_metadata(self) -> Path:
        path = save_json(self.metadata, self.run_dir / self.METADATA_FILE)
        logger.info("Saved experiment metadata: %s", path)
        return path

    def _check_ids(self, records: Sequence[ObservabilityRecord | EvaluationResult]) -> None:
        wrong = {r.experiment_id for r in records} - {self.metadata.experiment_id}
        if wrong:
            raise ValueError(f"Records belong to a different experiment: {sorted(wrong)}")

    def log_observations(self, records: Sequence[ObservabilityRecord]) -> int:
        self._check_ids(records)
        return append_jsonl(records, self.observability_path)

    def log_evaluations(self, results: Sequence[EvaluationResult]) -> int:
        self._check_ids(results)
        return append_jsonl(results, self.evaluation_path)

    def load_observations(self) -> list[ObservabilityRecord]:
        if not self.observability_path.exists():
            return []
        return read_jsonl(self.observability_path, ObservabilityRecord)

    def load_evaluations(self) -> list[EvaluationResult]:
        if not self.evaluation_path.exists():
            return []
        return read_jsonl(self.evaluation_path, EvaluationResult)
