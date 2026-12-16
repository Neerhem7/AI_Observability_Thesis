"""Controlled fault injection (entry point).

Implemented in the ``src.faults`` package (see its docstring and the README
section "Controlled failure injection (QASPER)"). Every injected fault is
described by a ``FaultInjectionMetadata`` record (``fault_id`` = the
experiment case ID) and linked to observability records through
``ObservabilityRecord.fault_id``.

Taxonomy (``src.schemas.FailureType``):
    semantic:    retrieval_failure, evidence_failure, generation_failure,
                 summary_degradation (interface only)
    operational: latency_anomaly, execution_error, token_anomaly (defined, not simulated)
"""

from src.faults import INJECTOR_VERSION, SCENARIOS  # noqa: F401
from src.faults.run_faults import fault_settings_from_config, run_fault_experiment  # noqa: F401
