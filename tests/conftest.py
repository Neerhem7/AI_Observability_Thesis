"""Shared pytest fixtures.

Tests never touch the real data/results directories: ``tmp_config`` points
all paths at a temporary directory.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from src.config import load_config


@pytest.fixture(scope="session")
def project_config() -> dict[str, Any]:
    """The real project configuration (read-only use)."""
    return load_config()


# Test isolation (Milestone 7M revision). Runner tests never inherit run-time choices from the real config:
# every execution gate is closed and the retry policy is set explicitly. The real config keeps its own values
# (e.g. pilot.retry.max_retries: 0, used by run hybrid_real_pilot_20261215T234144Z_61163c).
REFERENCE_RETRY = {"max_retries": 3, "initial_backoff_seconds": 2.0, "max_backoff_seconds": 60.0, "jitter": 0.1}
CLOSED_GATE = {"approved": False, "max_requests": None, "max_cost": None, "currency": None, "acknowledgement": None}


def isolate_hybrid(cfg: dict[str, Any], retry: dict[str, Any] | None = None) -> dict[str, Any]:
    """Close every hybrid execution gate and pin the retry policy (default: the 7E-7I reference, 3 retries)."""
    hx = cfg["hybrid_experiment"]
    hx["pilot"]["retry"] = dict(REFERENCE_RETRY if retry is None else retry)
    hx["pilot"]["gate"] = dict(CLOSED_GATE)
    if "validation" in hx:
        hx["validation"]["gate"] = dict(CLOSED_GATE)
    hx["smoke_test"]["gate"] = {**hx["smoke_test"]["gate"], "approved": False, "acknowledgement": None}
    return cfg


@pytest.fixture
def reference_pilot_config(project_config: dict[str, Any]) -> dict[str, Any]:
    """The real config with closed gates and the reference retry policy (3 retries): the configuration the
    stored pre-run pilot dry runs (spec hash 099beb) were made with."""
    return isolate_hybrid(copy.deepcopy(project_config))


@pytest.fixture
def tmp_config(project_config: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    """A copy of the project config with every path redirected into ``tmp_path``."""
    cfg = copy.deepcopy(project_config)
    for name, ds in cfg["datasets"].items():
        ds["raw_dir"] = str(tmp_path / "data" / "raw" / name)
        ds["processed_dir"] = str(tmp_path / "data" / "processed" / name)
    cfg["outputs"] = {k: str(tmp_path / v) for k, v in cfg["outputs"].items()}
    cfg["observability"]["logging"]["log_file"] = str(tmp_path / "logs" / "test.log")
    return cfg
