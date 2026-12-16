"""Comparative failure detection (Milestone 5).

features       registry, detector allowlists, leakage audit
dataset        detection dataset from fault-injection runs (one per official split), tasks, eligibility
rules          Baseline 1: transparent rule-based detectors
logreg         Baseline 2: logistic regression pipeline
metrics        P/R/F1/AP, confusion matrices, grouped bootstrap, per-category analysis
plots          comparison charts
run_detection  runner + CLI (python -m src.detection.run_detection)
"""
