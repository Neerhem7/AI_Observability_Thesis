"""QASPER raw-data access: explicit download, read-only loading, schema inspection.

Source
------
The official Hugging Face dataset ``allenai/qasper`` consists of a loading
script (``qasper.py``) that downloads the official AllenAI v0.3 archives
(``qasper-train-dev-v0.3.tgz``, ``qasper-test-and-evaluator-v0.3.tgz``) and maps
``train``/``dev``/``test`` to the HF splits ``train``/``validation``/``test``.
Recent ``datasets`` releases no longer execute loading scripts, so we load
the Parquet export that Hugging Face generates from that script, on the
``refs/convert/parquet`` branch. The commit is pinned in the config
(``datasets.qasper.hf_revision``) so every run sees the same data.

Raw-data policy
---------------
* Nothing is downloaded implicitly: only ``download_qasper`` (called by the
  ``download`` CLI command) touches the network.
* The snapshot is written once to ``data/raw/qasper/hf_snapshot/`` with a
  ``DOWNLOAD_MANIFEST.json`` and is never overwritten. To re-download, delete
  the folder by hand.
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import get_dataset_config
from src.preprocessing import deterministic_sample

logger = logging.getLogger(__name__)

SNAPSHOT_DIRNAME = "hf_snapshot"
MANIFEST_FILENAME = "DOWNLOAD_MANIFEST.json"
DEFAULT_HF_DATASET_ID = "allenai/qasper"


class QasperSnapshotError(RuntimeError):
    """Raised when the raw QASPER snapshot is missing, incomplete or would be overwritten."""


def _require_datasets() -> Any:
    """Import ``datasets`` lazily with a helpful message (it is an optional extra)."""
    try:
        import datasets  # noqa: WPS433 (runtime import on purpose)
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "The Hugging Face `datasets` package is required for QASPER. "
            "Install it with: pip install -e '.[data]'"
        ) from exc
    return datasets


def qasper_settings(config: dict[str, Any]) -> dict[str, Any]:
    """QASPER section of the config, with resolved paths and defaults filled in."""
    ds = get_dataset_config(config, "qasper")
    pilot = ds.get("pilot") or {}
    return {
        "raw_dir": ds["raw_dir"],
        "processed_dir": ds["processed_dir"],
        "hf_dataset_id": ds.get("hf_dataset_id", DEFAULT_HF_DATASET_ID),
        "hf_revision": ds.get("hf_revision"),
        "pilot_enabled": bool(pilot.get("enabled", False)),
        "pilot_examples_per_split": int(pilot.get("examples_per_split", 20)),
        "seed": int(config["random_seed"]),
    }


def snapshot_dir(raw_dir: Path) -> Path:
    return Path(raw_dir) / SNAPSHOT_DIRNAME


# ---------------------------------------------------------------------------
# Download (explicit, never overwrites)
# ---------------------------------------------------------------------------
def download_qasper(
    raw_dir: Path,
    hf_dataset_id: str = DEFAULT_HF_DATASET_ID,
    revision: str | None = None,
) -> Path:
    """Download QASPER from Hugging Face and save a raw snapshot under ``raw_dir``.

    Refuses to run if a snapshot already exists. The snapshot is written to a
    temporary folder first and renamed at the end, so an interrupted download
    never leaves a half-written snapshot behind.
    """
    raw_dir = Path(raw_dir)
    target = snapshot_dir(raw_dir)
    if target.exists():
        raise QasperSnapshotError(
            f"Raw snapshot already exists at {target}. It is never overwritten; "
            "delete it manually if you really want to download again."
        )
    if revision is None:
        logger.warning(
            "No hf_revision configured: downloading the latest version, which is not reproducible."
        )

    datasets = _require_datasets()
    logger.info("Downloading %s (revision=%s) ...", hf_dataset_id, revision)
    try:
        dataset_dict = datasets.load_dataset(hf_dataset_id, revision=revision)
    except Exception as exc:
        raise QasperSnapshotError(
            f"Could not load {hf_dataset_id} at revision {revision}: {exc}"
        ) from exc

    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp = raw_dir / f".{SNAPSHOT_DIRNAME}.partial"
    if tmp.exists():
        shutil.rmtree(tmp)  # leftover from an interrupted earlier run (never the real snapshot)
    try:
        dataset_dict.save_to_disk(str(tmp))
        manifest = {
            "hf_dataset_id": hf_dataset_id,
            "hf_revision": revision,
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
            "datasets_version": datasets.__version__,
            "splits": {name: split.num_rows for name, split in dataset_dict.items()},
            "unit": "one row = one paper",
            "source_note": "Parquet export (refs/convert/parquet) of the official "
            "allenai/qasper loading script, which reads AllenAI's QASPER v0.3 release.",
            "license": "CC BY 4.0",
        }
        (tmp / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp.rename(target)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    logger.info("Saved raw QASPER snapshot to %s: %s", target, manifest["splits"])
    return target


# ---------------------------------------------------------------------------
# Read-only loading
# ---------------------------------------------------------------------------
def read_manifest(raw_dir: Path) -> dict[str, Any]:
    path = snapshot_dir(raw_dir) / MANIFEST_FILENAME
    if not path.exists():
        raise QasperSnapshotError(f"Snapshot manifest missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_raw_snapshot(raw_dir: Path) -> Any:
    """Load the saved raw snapshot as a ``datasets.DatasetDict`` (read-only, no network)."""
    target = snapshot_dir(raw_dir)
    if not target.exists():
        raise QasperSnapshotError(
            f"No raw QASPER snapshot at {target}. Run: python -m src.data.qasper_pipeline download"
        )
    datasets = _require_datasets()
    try:
        return datasets.load_from_disk(str(target))
    except Exception as exc:
        raise QasperSnapshotError(f"Could not read raw snapshot {target}: {exc}") from exc


def select_pilot_indices(num_rows: int, n: int, seed: int) -> list[int]:
    """Reproducible pilot selection: ``n`` row indices (seeded, original order kept)."""
    return deterministic_sample(list(range(num_rows)), n, seed)


# ---------------------------------------------------------------------------
# Schema inspection
# ---------------------------------------------------------------------------
def feature_to_tree(feature: Any) -> Any:
    """Turn a ``datasets`` Features object into a plain nested description.

    Leaves are dtype strings (e.g. "string", "bool"); a ``Sequence``/``List``
    of fields is shown as ``{"__list_of__": {...}}``.
    """
    datasets = _require_datasets()
    if isinstance(feature, dict):  # Features and plain dict feature specs
        return {k: feature_to_tree(v) for k, v in feature.items()}
    if isinstance(feature, datasets.Value):
        return feature.dtype
    inner = getattr(feature, "feature", None)
    if inner is not None:  # Sequence / List / LargeList
        return {"__list_of__": feature_to_tree(inner)}
    return type(feature).__name__


def _field_names_tree(tree: Any) -> Any:
    """Strip list wrappers so the tree only contains field names (for drift checks)."""
    if isinstance(tree, dict):
        if set(tree) == {"__list_of__"}:
            return _field_names_tree(tree["__list_of__"])
        return {k: _field_names_tree(v) for k, v in tree.items()}
    return None


def _python_type_tree(value: Any, depth: int = 0) -> Any:
    """Python types of an actual example (how values arrive after loading)."""
    if depth > 10:
        return "..."
    if isinstance(value, dict):
        return {k: _python_type_tree(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        inner = _python_type_tree(value[0], depth + 1) if value else "empty"
        return [inner]
    return type(value).__name__


def inspect_snapshot(dataset_dict: Any) -> dict[str, Any]:
    """Document the actual structure of the loaded dataset (splits, fields, types)."""
    from src.data.qasper_preprocessing import find_unmapped_fields

    splits: dict[str, Any] = {}
    feature_tree: Any = None
    for name, split in dataset_dict.items():
        feature_tree = feature_to_tree(split.features)
        first = split[0] if split.num_rows else {}
        splits[name] = {
            "num_rows (papers)": split.num_rows,
            "column_names": split.column_names,
            "arrow_schema": str(split.data.schema),
            "example_python_types": _python_type_tree(first),
            "example_paper_id": first.get("id"),
        }
    unmapped = find_unmapped_fields(_field_names_tree(feature_tree) or {})
    feature_trees = {n: feature_to_tree(s.features) for n, s in dataset_dict.items()}
    return {
        "splits": splits,
        "features": feature_tree,
        "features_identical_across_splits": len({json.dumps(t, sort_keys=True) for t in feature_trees.values()}) == 1,
        "fields_not_mapped_by_preprocessing": unmapped,
    }


def inspection_markdown(report: dict[str, Any], manifest: dict[str, Any]) -> str:
    """Render the inspection report as Markdown documentation."""
    lines = [
        "# QASPER raw dataset structure (inspected)",
        "",
        "Generated by `python -m src.data.qasper_pipeline inspect` from the raw snapshot.",
        "",
        f"- Source: `{manifest.get('hf_dataset_id')}` @ `{manifest.get('hf_revision')}`",
        f"- Downloaded: {manifest.get('downloaded_at')} with datasets {manifest.get('datasets_version')}",
        f"- Unit: {manifest.get('unit')}",
        f"- Licence: {manifest.get('license')}",
        "",
        "## Splits",
        "",
        "| split | papers (rows) | columns |",
        "|---|---|---|",
    ]
    for name, s in report["splits"].items():
        lines.append(f"| {name} | {s['num_rows (papers)']} | {', '.join(s['column_names'])} |")
    lines += [
        "",
        f"Features identical across splits: **{report['features_identical_across_splits']}**",
        "",
        "## Features (Hugging Face types)",
        "",
        "```json",
        json.dumps(report["features"], indent=2),
        "```",
        "",
        "## Python types of a loaded example",
        "",
        "Shows how nested values actually arrive: a `Sequence` of objects is a "
        "dict of parallel lists.",
        "",
        "```json",
        json.dumps(next(iter(report["splits"].values()))["example_python_types"], indent=2),
        "```",
        "",
        "## Fields not mapped by preprocessing",
        "",
        ", ".join(report["fields_not_mapped_by_preprocessing"]) or "None: every field is mapped.",
        "",
    ]
    return "\n".join(lines)
