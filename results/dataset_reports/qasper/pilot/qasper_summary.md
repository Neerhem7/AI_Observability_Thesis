# QASPER dataset summary (pilot)

- **source**: allenai/qasper
- **revision**: 06806e4608976fc2fac0a090ac425d5b2b29caf4
- **mode**: pilot
- **pilot_examples_per_split**: 20
- **random_seed**: 42
- **created_at**: 2026-12-13T00:09:07.885693+00:00

## Totals

| metric | value |
|---|---|
| total records (questions) | 218 |
| papers | 60 |
| questions | 218 |
| answer annotations | 409 |
| papers skipped (malformed) | 0 |
| questions skipped (malformed) | 0 |

## Split sizes

| split | raw papers | selected papers | processed papers | questions | annotations |
|---|---|---|---|---|---|
| train | 888 | 20 | 20 | 68 | 71 |
| validation | 281 | 20 | 20 | 78 | 140 |
| test | 416 | 20 | 20 | 72 | 198 |

## Answer-type distribution (per annotation)

| answer type | train | validation | test | overall |
|---|---|---|---|---|
| extractive | 41 (57.75%) | 72 (51.43%) | 86 (43.43%) | 199 (48.66%) |
| abstractive | 14 (19.72%) | 38 (27.14%) | 47 (23.74%) | 99 (24.21%) |
| yes_no | 8 (11.27%) | 18 (12.86%) | 35 (17.68%) | 61 (14.91%) |
| unanswerable | 8 (11.27%) | 12 (8.57%) | 30 (15.15%) | 50 (12.22%) |

## Annotations per question / type agreement (overall)

| annotations per question | questions |
|---|---|
| 1 | 82 (37.61%) |
| 2 | 89 (40.83%) |
| 3 | 39 (17.89%) |
| 4 | 8 (3.67%) |

| agreement | questions |
|---|---|
| questions_with_single_annotation | 82 |
| questions_all_annotators_same_type | 87 |
| questions_annotators_differ_in_type | 49 |

## Evidence (overall)

| metric | value |
|---|---|
| evidence_items | 543 |
| figure_or_table_evidence (FLOAT SELECTED) | 62 |
| paragraph_evidence_found_verbatim_in_full_text | 462 |
| paragraph_evidence_not_found_in_full_text | 19 |
| answerable_annotations_without_evidence | 17 |
| answerable_annotations | 359 |

## Missing values (overall)

Note: several answer fields are empty *by design* for some answer types (e.g. `free_form_answer` is empty for extractive answers; `yes_no` is null for non-boolean answers). Missing does not mean erroneous.

### paper_level

| field | missing | total | missing % |
|---|---|---|---|
| title | 0 | 60 | 0.0 |
| abstract | 0 | 60 | 0.0 |
| full_text | 0 | 60 | 0.0 |
| figures_and_tables | 2 | 60 | 3.33 |
| questions | 0 | 60 | 0.0 |

### question_level

| field | missing | total | missing % |
|---|---|---|---|
| question | 0 | 218 | 0.0 |
| answers | 0 | 218 | 0.0 |
| nlp_background | 51 | 218 | 23.39 |
| topic_background | 61 | 218 | 27.98 |
| paper_read | 61 | 218 | 27.98 |
| search_query | 172 | 218 | 78.9 |
| question_writer | 0 | 218 | 0.0 |

### answer_level

| field | missing | total | missing % |
|---|---|---|---|
| annotation_id | 0 | 409 | 0.0 |
| worker_id | 0 | 409 | 0.0 |
| answer_type (no answer content) | 0 | 409 | 0.0 |
| extractive_spans | 210 | 409 | 51.34 |
| free_form_answer | 310 | 409 | 75.79 |
| yes_no | 348 | 409 | 85.09 |
| evidence | 67 | 409 | 16.38 |
| highlighted_evidence | 65 | 409 | 15.89 |

## Data-quality issues recorded during conversion

| issue | count |
|---|---|
| answerable_without_evidence | 17 |

Unmapped raw fields: none
