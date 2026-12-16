"""RAGTruth runtime observability signals (Milestone 7B).

Only ``runtime_quality`` signals are computed: proxies derived from what a RAG
application sees at runtime (the prompt, the question, the retrieved context or
structured source data, and the generated response). Annotations, derived
labels, the ``quality`` field and identifiers never reach the extractor.

Modules: ``inputs`` (clean runtime input object), ``common`` / ``qa`` /
``summary`` / ``data2txt`` (signal functions), ``extract`` (single entry point),
``features`` (registry + allowlists + leakage audit), ``analysis``,
``integrity``, ``run`` (CLI).
"""
