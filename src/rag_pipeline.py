"""RAG application pipeline (PLACEHOLDER).

Planned for the baseline-experiment phase (notebook 04). Intended stages,
each instrumented with an ``ObservabilityRecord``:

1. Chunk documents (``retrieval.chunk_size`` / ``chunk_overlap``).
2. Retrieve top-k chunks (``retrieval.retriever_type``, ``top_k``).
3. Build the prompt (``prompts.version``).
4. Call the model (``model.*``), timing latency and counting tokens.
5. Return the answer plus observability signals.

The full-context baseline (no retrieval) is implemented in
``src/experiments/run_qa.py``; this module is reserved for the retrieval variant.

Nothing is implemented here yet: retriever, model and prompt choices are open
research decisions recorded as placeholders in ``configs/experiment_config.yaml``.
"""
