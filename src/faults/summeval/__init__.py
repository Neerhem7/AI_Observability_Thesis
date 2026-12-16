"""SummEval controlled summary degradations (Milestone 6C).

Separate from the QASPER fault framework in ``src/faults`` (which is unchanged;
its ``summary_faults`` module stays an interface placeholder). Modules:

* ``text``       - sentence spans, normalised tokens, surface style
* ``transforms`` - degradations A-E (omission, contradiction, irrelevant
                   insertion, repetition, truncation) + contradiction re-verification
* ``build``      - originals + degraded copies, exclusions, duplicate flags (no I/O)
* ``integrity``  - audit checks (linkage, hashes, no annotations, splits, ...)
* ``run``        - CLI: ``python -m src.faults.summeval.run``

Injected labels describe the transformation; they do not prove that a modified
summary is unreliable and are not human quality judgements.
"""
