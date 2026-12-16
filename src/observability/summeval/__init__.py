"""SummEval runtime observability signals (Milestone 6D).

* ``signals``   - runtime quality signals from (summary, source article) only
* ``features``  - registry (5 categories), explicit allowlist, leakage audit
* ``analysis``  - descriptive statistics, correlations, label-association diagnostics (offline)
* ``integrity`` - integrity and leakage checks
* ``run``       - CLI: ``python -m src.observability.summeval.run``

Signals are proxies, not measures of factual correctness. SummEval has no
operational telemetry; none is produced.
"""
