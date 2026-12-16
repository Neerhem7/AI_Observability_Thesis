"""RAGTruth comparative hallucination detection (Milestone 7C).

Quality-only detection of annotated hallucinations from the Milestone 7B
runtime-quality signals, per task (QA, Summary, Data2txt). RAGTruth has no
generation telemetry, so no operational-only or hybrid detector is built.
Reuses the Milestone 6E detectors (``src.detection.summeval.models``), metrics
and grouped bootstrap; adds RAGTruth targets, a source-grouped validation split,
task feature families and confounding analyses.
"""
