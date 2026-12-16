"""RAGTruth data pipeline (Milestone 7A): download, inspect, preprocess, report.

Modules
-------
``download``      pinned official download, hash verification, raw integrity check
``loader``        read-only line-by-line access to the raw JSONL files
``labels``        annotation semantics, the documented label mapping and the
                  derived response-level label rule
``preprocessing`` raw lines -> validated schema records (+ exclusions)
``integrity``     span/offset checks and split/cross-split integrity analysis
``statistics``    dataset statistics, inspection report and Markdown rendering
``pipeline``      CLI: ``python -m src.data.ragtruth.pipeline download|inspect|preprocess|all``

This milestone covers data only: no RAG application, no observability signals and
no detection models. Annotation labels and spans are ground truth for *offline*
evaluation and must never be used as runtime detector features.
"""
