# QASPER dataset summary (full)

- **source**: allenai/qasper
- **revision**: 06806e4608976fc2fac0a090ac425d5b2b29caf4
- **mode**: full
- **pilot_examples_per_split**: None
- **random_seed**: 42
- **created_at**: 2026-12-13T00:09:10.634257+00:00

## Totals

| metric | value |
|---|---|
| total records (questions) | 5049 |
| papers | 1585 |
| questions | 5049 |
| answer annotations | 7993 |
| papers skipped (malformed) | 0 |
| questions skipped (malformed) | 0 |

## Split sizes

| split | raw papers | selected papers | processed papers | questions | annotations |
|---|---|---|---|---|---|
| train | 888 | 888 | 888 | 2593 | 2675 |
| validation | 281 | 281 | 281 | 1005 | 1764 |
| test | 416 | 416 | 416 | 1451 | 3554 |

## Answer-type distribution (per annotation)

| answer type | train | validation | test | overall |
|---|---|---|---|---|
| extractive | 1363 (50.95%) | 962 (54.54%) | 1817 (51.13%) | 4142 (51.82%) |
| abstractive | 622 (23.25%) | 431 (24.43%) | 878 (24.7%) | 1931 (24.16%) |
| yes_no | 409 (15.29%) | 208 (11.79%) | 493 (13.87%) | 1110 (13.89%) |
| unanswerable | 281 (10.5%) | 163 (9.24%) | 366 (10.3%) | 810 (10.13%) |

## Annotations per question / type agreement (overall)

| annotations per question | questions |
|---|---|
| 1 | 2796 (55.38%) |
| 2 | 1648 (32.64%) |
| 3 | 531 (10.52%) |
| 4 | 65 (1.29%) |
| 5 | 6 (0.12%) |
| 6 | 3 (0.06%) |

| agreement | questions |
|---|---|
| questions_with_single_annotation | 2796 |
| questions_all_annotators_same_type | 1404 |
| questions_annotators_differ_in_type | 849 |

## Evidence (overall)

| metric | value |
|---|---|
| evidence_items | 12761 |
| figure_or_table_evidence (FLOAT SELECTED) | 1098 |
| paragraph_evidence_found_verbatim_in_full_text | 10738 |
| paragraph_evidence_not_found_in_full_text | 925 |
| answerable_annotations_without_evidence | 213 |
| answerable_annotations | 7183 |

## Missing values (overall)

Note: several answer fields are empty *by design* for some answer types (e.g. `free_form_answer` is empty for extractive answers; `yes_no` is null for non-boolean answers). Missing does not mean erroneous.

### paper_level

| field | missing | total | missing % |
|---|---|---|---|
| title | 0 | 1585 | 0.0 |
| abstract | 0 | 1585 | 0.0 |
| full_text | 1 | 1585 | 0.06 |
| figures_and_tables | 34 | 1585 | 2.15 |
| questions | 0 | 1585 | 0.0 |

### question_level

| field | missing | total | missing % |
|---|---|---|---|
| question | 0 | 5049 | 0.0 |
| answers | 0 | 5049 | 0.0 |
| nlp_background | 1173 | 5049 | 23.23 |
| topic_background | 1324 | 5049 | 26.22 |
| paper_read | 1324 | 5049 | 26.22 |
| search_query | 3511 | 5049 | 69.54 |
| question_writer | 0 | 5049 | 0.0 |

### answer_level

| field | missing | total | missing % |
|---|---|---|---|
| annotation_id | 0 | 7993 | 0.0 |
| worker_id | 0 | 7993 | 0.0 |
| answer_type (no answer content) | 0 | 7993 | 0.0 |
| extractive_spans | 3851 | 7993 | 48.18 |
| free_form_answer | 6062 | 7993 | 75.84 |
| yes_no | 6883 | 7993 | 86.11 |
| evidence | 1023 | 7993 | 12.8 |
| highlighted_evidence | 998 | 7993 | 12.49 |

## Data-quality issues recorded during conversion

| issue | count |
|---|---|
| answerable_without_evidence | 213 |
| full_text_missing | 1 |
| section_name_missing | 20 |

Unmapped raw fields: none
