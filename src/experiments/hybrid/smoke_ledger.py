"""Smoke-test scope of the cumulative ledger (7E). Thin wrapper: the one implementation is ``cumulative_ledger``.

Kept so that the 7E interface (``init_ledger(root, ceilings)``, ``status(root, ceilings, limits)``, ...) and the
existing smoke ledger file stay valid unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import cumulative_ledger as cl
from .cumulative_ledger import (LEDGER_FILE, LOCK_FILE, CumulativeLedger, SmokeLedgerError, outstanding,  # noqa: F401
                                replay, summary)

SCOPE = cl.SMOKE
LEDGER_VERSION = SCOPE.ledger_version
SmokeBudgetLedger = CumulativeLedger


def load_entries(root: Path, hard_ceilings: dict[str, Any]) -> list[dict[str, Any]]:
    return cl.load_entries(root, hard_ceilings, SCOPE)


def reconcile(entries: list[dict[str, Any]], real_dir: Path) -> None:
    cl.reconcile(entries, real_dir, SCOPE)


def open_ledger(root: Path, hard_ceilings: dict[str, Any]):
    return cl.open_ledger(root, hard_ceilings, SCOPE)


def status(root: Path, hard_ceilings: dict[str, Any], limits: dict[str, Any]) -> dict[str, Any]:
    return cl.status(root, hard_ceilings, limits, SCOPE)


def init_ledger(root: Path, hard_ceilings: dict[str, Any]) -> dict[str, Any]:
    return cl.init_ledger(root, hard_ceilings, SCOPE)


def _lock(root: Path):
    return cl._lock(root, SCOPE)
