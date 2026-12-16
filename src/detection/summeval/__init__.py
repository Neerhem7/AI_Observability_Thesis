"""SummEval comparative failure detection (Milestone 6E): quality-only detection of
INJECTED degradations from the 6D runtime-quality signals.

* ``data``        - verified inputs (6D table + 6C targets), tasks, duplicate ambiguity
* ``featuresets`` - full vs conservative feature sets (train-only decisions)
* ``models``      - baselines, transparent rules, logistic regression
* ``evaluate``    - metrics, document-grouped bootstrap (reuses src.detection.metrics)
* ``experiment``  - fit (train/validation) and evaluate (test, once)
* ``audit``       - leakage and integrity checks
* ``run``         - CLI: ``python -m src.detection.summeval.run``

Targets mark an injected intervention, not a verified quality failure or
hallucination. No operational/hybrid detector: SummEval has no telemetry.
"""
