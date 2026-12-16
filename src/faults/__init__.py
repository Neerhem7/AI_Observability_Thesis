"""Controlled failure injection framework (QASPER; SummEval interface only).

Modules
-------
common          seeds, case IDs, scenario specs, FaultInjectionMetadata builder
evidence        locating annotated evidence (shared with the evaluator's classes)
context_faults  Scenario A (irrelevant context -> retrieval_failure),
                Scenario B (evidence removal  -> evidence_failure)
response_faults Scenario C (unsupported claim insertion -> generation_failure)
summary_faults  Scenario D interface (summary_degradation; not implemented)
operational     latency_anomaly / execution_error simulation; token_anomaly defined only
split_integrity no-leakage and traceability checks
run_faults      experiment runner + CLI (python -m src.faults.run_faults)

Ground-truth labels come only from the injection process. Semantic failures
and operational anomalies are never combined in one case.
"""

from src.faults.common import INJECTOR_VERSION, SCENARIOS, case_id, derive_seed

__all__ = ["INJECTOR_VERSION", "SCENARIOS", "case_id", "derive_seed"]
