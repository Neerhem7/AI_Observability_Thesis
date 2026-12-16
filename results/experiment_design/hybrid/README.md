# Milestone 7D: Hybrid experiment design (no real inference)

This folder holds the design for a future experiment. In that experiment, **new** responses are generated for RAGTruth inputs. Each request records **real operational telemetry**. Each new response gets an **independent human annotation**. Three detectors are then compared: quality-only, operational-only and hybrid.

Milestone 7D makes **no LLM call of any kind**. The only provider that runs here is `MockProvider`. Everything under `mock_validation/` is **simulated** and must never be used as an observation.

## Status

| Item | State |
|---|---|
| Telemetry schema and instrumentation (`src/experiments/hybrid/telemetry.py`, `instrumentation.py`) | implemented; mock-validated |
| Pilot specification and execution gate (`experiment_spec.py`) | implemented; real execution refused by default |
| Annotation schema and guidelines (`annotation_schema.py`, `annotation_guidelines.md`) | implemented; **no real annotations exist** |
| Feature families and leakage audit (`features.py`) | implemented; quality family reuses the 7B extractor unchanged |
| Integrity checks (`integrity.py`) | implemented |
| Real inference, real telemetry, real annotations, detector results | **not done**: requires a separate, user-approved step |

## Documents

| File | Content |
|---|---|
| `architecture_and_gaps.md` | inspection of the existing provider layer and what it does / does not expose |
| `telemetry_schema.md` | every telemetry field, its provenance class and when it is null |
| `instrumentation_spec.md` | how attempts, retries, latency and usage are captured |
| `task_input_specs.md` | per-task inputs, prompt, sampling and pilot partitions, generation settings, run ids |
| `annotation_guidelines.md` | annotation categories, procedure, adjudication and agreement |
| `feature_families_and_leakage_rules.md` | quality / operational / hybrid allowlists and the exclusion rules |
| `hybrid_evaluation_protocol.md` | splits, model and threshold selection, metrics, CIs and paired comparisons |
| `cost_and_api_safeguards.md` | how a paid call is prevented, and what a safe future configuration looks like |
| `mock_test_report.md` | the mock validation run: scenarios and integrity checks |
| `limitations_and_unresolved_decisions.md` | open questions, and the exact checklist for the first real pilot |
| `milestone_7m_annotation_assistant_design.md`, `milestone_7m_design_revision_report.md` | 7M annotation assistant and protocol v2 |
| `ai_proposal_instructions.md`, `*_schema.json` | instructions and schemas for AI proposals, human records and adjudications |
| `annotation_app_README.md`, `milestone_7n_annotation_app_report.md` | 7N local annotation app |
| `milestone_7o_single_annotator_ai_proposals_report.md` | 7O amendment 01 (single human annotator) and the sealed AI proposals |
| `milestone_7o_provenance_audit.md` | 7O independence and provenance audit of the run_01 proposals |
| `milestone_7p_independent_proposals_run02.md` | 7P run_02: sandboxed, gateway-logged, budget-capped proposal generation (architecture, tests, dry-run) |

## Generated artefacts

These are written by `python -m src.experiments.hybrid.design_docs` from the code.

| File | Content |
|---|---|
| `telemetry_schema.json` | JSON schema of `OperationalTelemetry` plus the allowed provenance for each field |
| `annotation_schema.json` | JSON schemas of `Annotation` and `AdjudicatedLabel` |
| `pilot_config_template.yaml` | the pilot configuration; every real-run field is unset |
| `task_input_specs.json` | the input fields used for each task |
| `feature_family_allowlists.json` | the column list for each family and task, plus the excluded telemetry fields and the forbidden patterns |
| `source_availability.json` | the number of official-train context groups available in each task × corpus |
| `mock_validation/<hybrid_mock_…>/` | **SIMULATED** mock-run outputs, with a `SIMULATED_DATA.txt` notice and a manifest |

## Reproduce

```bash
python -m src.experiments.hybrid.design_docs   # regenerates the JSON / YAML artefacts
python -m src.experiments.hybrid.run_mock      # writes a new mock_validation/<run_id>/ (never overwrites)
pytest tests/test_hybrid_experiment.py
```
