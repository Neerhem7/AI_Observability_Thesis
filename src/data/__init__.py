"""Dataset-specific loading, preprocessing and statistics.

One module per dataset and stage (e.g. ``qasper_loader``,
``qasper_preprocessing``) so SummEval and RAGTruth can be added alongside
without touching QASPER code. Generic, dataset-agnostic helpers stay in
``src.preprocessing``; the common loader interface stays in ``src.data_loader``.
"""
