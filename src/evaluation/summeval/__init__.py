"""SummEval evaluation: automatic summary-quality metrics vs. human ratings (Milestone 6B).

Modules
-------
data         load + verify the processed SummEval files; per-summary human aggregates
metrics      automatic metrics (ROUGE, source overlap, optional BERTScore) with metadata
human        human-rating statistics (individual ratings kept; aggregates are derived views)
correlation  Pearson / Spearman (+ Kendall point estimates), document-grouped bootstrap CIs
splits       reproducible document-level split utility (not used by the exploratory analysis)
plots        static charts
run          CLI: python -m src.evaluation.summeval.run

All analysis here is exploratory and descriptive over the full dataset: there is
no held-out evaluation. Automatic metrics and human ratings are offline
evaluation quantities; none of them is a runtime observability signal.
"""
