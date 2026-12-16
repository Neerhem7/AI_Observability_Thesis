"""Failure detection from observability signals (entry point).

Implemented in ``src.detection`` (see its docstring and the README section
"Comparative failure detection (QASPER)"): quality-only, operational-only and
hybrid detectors (rules and logistic regression), evaluated against labels from
the controlled fault-injection process, with an automated leakage audit.
"""

from src.detection.features import DETECTOR_FEATURES, audit_features  # noqa: F401
from src.detection.run_detection import run_detection  # noqa: F401
