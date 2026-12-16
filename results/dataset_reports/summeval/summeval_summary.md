# SummEval dataset report

Created: 2026-12-13T06:37:26.569055+00:00 · source: https://github.com/Yale-LILY/SummEval (README at commit `81b59ad53d63cb6009764240853c91235a44e238`) · annotations SHA-256 `f0d4166e0cdeb439b387c4449634b067b7e9f721b9ef4c2b722f6b7550d3d6ab`

Real dataset (official SummEval annotations + original CNN/DailyMail stories). No mock data.

## Counts

| quantity | value |
|---|---|
| raw annotation lines | 1600 |
| summary records (document × system) | 1600 |
| excluded lines | 0  |
| documents (CNN/DailyMail articles) | 100 |
| documents with paired article text | 100 |
| systems | 16 |
| expert annotations | 4800 |
| crowd annotations | 8000 |
| individual expert ratings | 19200 |
| individual crowd ratings | 32000 |
| reference summaries | 1100 |
| summaries per document | {"16": 100} |
| references per document | {"11": 100} |
| news source (documents) | {"dailymail": 87, "cnn": 13} |
| news source (summaries) | {"dailymail": 1392, "cnn": 208} |

## Splits

SummEval has no train/validation/test split. All 100 articles come from the CNN/DailyMail test split (ids 'cnn-test-*' / 'dm-test-*'); this is recorded as source_partition. Source partitions: {"cnn_dailymail_test": 1600}.

## Annotators

| group | annotations per summary | annotator ids in data |
|---|---|---|
| expert | {"3": 1600} | False |
| crowd | {"5": 1600} | False |

The raw file gives no annotator identifiers, so the number of distinct annotators cannot be counted from the data. Fabbri et al. (2021) describe 3 expert annotators and 5 crowd-worker annotations per summary; the per-summary counts above are measured from the file.

## Rating distributions (individual ratings, 1–5)

| group | dimension | 1 | 2 | 3 | 4 | 5 | missing | mean | median |
|---|---|---|---|---|---|---|---|---|---|
| expert | coherence | 340 (7.08%) | 812 (16.92%) | 1418 (29.54%) | 988 (20.58%) | 1242 (25.88%) | 0 | 3.413 | 3.0 |
| expert | consistency | 141 (2.94%) | 206 (4.29%) | 163 (3.4%) | 122 (2.54%) | 4168 (86.83%) | 0 | 4.66 | 5.0 |
| expert | fluency | 48 (1.0%) | 126 (2.62%) | 365 (7.6%) | 270 (5.62%) | 3991 (83.15%) | 0 | 4.673 | 5.0 |
| expert | relevance | 79 (1.65%) | 461 (9.6%) | 1201 (25.02%) | 1769 (36.85%) | 1290 (26.88%) | 0 | 3.777 | 4.0 |
| crowd | coherence | 145 (1.81%) | 486 (6.08%) | 1998 (24.98%) | 3475 (43.44%) | 1896 (23.7%) | 0 | 3.811 | 4.0 |
| crowd | consistency | 93 (1.16%) | 563 (7.04%) | 2250 (28.12%) | 2862 (35.77%) | 2232 (27.9%) | 0 | 3.822 | 4.0 |
| crowd | fluency | 125 (1.56%) | 631 (7.89%) | 2243 (28.04%) | 3396 (42.45%) | 1605 (20.06%) | 0 | 3.716 | 4.0 |
| crowd | relevance | 59 (0.74%) | 452 (5.65%) | 1568 (19.6%) | 3645 (45.56%) | 2276 (28.45%) | 0 | 3.953 | 4.0 |

Means/medians are descriptive only; processed data keeps every individual rating.

## Systems

| system | type | name (official README) | summaries | expert coherence mean | expert consistency mean | expert fluency mean | expert relevance mean |
|---|---|---|---|---|---|---|---|
| M0 | extractive | Lead-3 Baseline | 100 | 4.16 | 4.98 | 4.94 | 4.14 |
| M1 | extractive | Neural Document Summarization by Jointly Learning to Score and Select Sentences | 100 | 3.22 | 4.98 | 4.9 | 3.82 |
| M2 | extractive | BANDITSUM: Extractive Summarization as a Contextual Bandit | 100 | 3.28 | 4.99 | 4.83 | 3.81 |
| M5 | extractive | Learning to Extract Coherent Summary via Deep Reinforcement Learning | 100 | 3.71 | 4.97 | 4.81 | 4.06 |
| M8 | abstractive | Get To The Point: Summarization with Pointer-Generator Networks | 100 | 3.29 | 4.65 | 4.79 | 3.55 |
| M9 | abstractive | Fast Abstractive Summarization with Reinforce-Selected Sentence Rewriting | 100 | 2.38 | 4.67 | 4.5 | 3.52 |
| M10 | abstractive | Bottom-Up Abstractive Summarization | 100 | 2.73 | 4.25 | 4.42 | 3.38 |
| M11 | abstractive | Improving Abstraction in Text Summarization | 100 | 2.28 | 3.27 | 3.65 | 3.15 |
| M12 | abstractive | A Unified Model for Extractive and Abstractive Summarization using Inconsistency Loss | 100 | 3.6 | 4.96 | 4.85 | 3.85 |
| M13 | abstractive | Multi-Reward Reinforced Summarization with Saliency and Entailment | 100 | 3.44 | 4.82 | 4.86 | 3.83 |
| M14 | abstractive | Soft Layer-Specific Multi-Task Summarization with Entailment and Question Generation | 100 | 3.2 | 4.9 | 4.74 | 3.63 |
| M15 | abstractive | Closed-Book Training to Improve Summarization Encoder Memory | 100 | 3.35 | 4.94 | 4.8 | 3.67 |
| M17 | abstractive | Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5) | 100 | 4.0 | 4.93 | 4.93 | 4.23 |
| M20 | abstractive | Fine-Tuning GPT-2 from Human Preferences | 100 | 3.63 | 3.4 | 3.97 | 3.3 |
| M22 | abstractive | BART: Denoising Sequence-to-Sequence Pre-training | 100 | 4.18 | 4.94 | 4.9 | 4.25 |
| M23 | abstractive | PEGASUS: Pre-training with Extracted Gap-sentences for Abstractive Summarization | 100 | 4.16 | 4.91 | 4.88 | 4.26 |

## Missing values

| item | missing |
|---|---|
| empty summary text | 0 |
| document text | 0 |
| references (list) | 0 |
| empty reference strings | 0 |
| expert ratings | {"coherence": 0, "consistency": 0, "fluency": 0, "relevance": 0} |
| crowd ratings | {"coherence": 0, "consistency": 0, "fluency": 0, "relevance": 0} |
| summaries without expert annotations | 0 |
| summaries without crowd annotations | 0 |

## Duplicates

| item | value |
|---|---|
| duplicate (document, system) keys after preprocessing | 0 |
| lines excluded as duplicates | 0 |
| groups of identical summaries (same document, different systems) | 44 |
| extra copies in those groups | 52 |
| identical summary texts overall (extra copies) | 52 |
| duplicate document texts | 0 |

System pairs producing identical summaries: M0 = M2 (18), M0 = M1 (5), M12 = M14 (3), M13 = M15 (2), M2 = M13 = M23 (1), M1 = M2 = M5 = M14 (1), M2 = M15 (1), M17 = M23 (1), M0 = M1 = M13 = M15 (1), M13 = M14 = M15 (1), M12 = M15 (1), M0 = M13 (1), M8 = M12 (1), M8 = M13 (1), M0 = M12 (1), M0 = M1 = M2 (1), M8 = M15 (1), M0 = M2 = M5 (1), M14 = M15 (1), M1 = M2 (1)

Identical summaries from different systems are distinct system outputs with their own ratings: kept and reported, not removed.

## Annotator consistency (descriptive)

| group | dimension | all annotators agree (%) | mean within-summary SD | range (max−min) distribution |
|---|---|---|---|---|
| expert | coherence | 12.5 | 0.598 | {"0": 200, "1": 681, "2": 717, "3": 2} |
| expert | consistency | 83.75 | 0.094 | {"0": 1340, "1": 195, "2": 65} |
| expert | fluency | 74.44 | 0.165 | {"0": 1191, "1": 247, "2": 161, "3": 1} |
| expert | relevance | 14.25 | 0.534 | {"0": 228, "1": 847, "2": 525} |
| crowd | coherence | 51.06 | 0.389 | {"0": 817, "1": 192, "2": 378, "3": 168, "4": 45} |
| crowd | consistency | 51.06 | 0.402 | {"0": 817, "1": 176, "2": 376, "3": 190, "4": 41} |
| crowd | fluency | 51.12 | 0.393 | {"0": 818, "1": 191, "2": 356, "3": 194, "4": 41} |
| crowd | relevance | 51.19 | 0.374 | {"0": 819, "1": 220, "2": 375, "3": 160, "4": 26} |

Summaries where all annotations are identical on all four dimensions: expert 46, crowd 807 (of 1600).

## Lengths (whitespace-separated tokens (not model tokens))

| text | n | min | p25 | median | mean | p75 | max |
|---|---|---|---|---|---|---|---|
| document_words | 100 | 100 | 281.75 | 367.0 | 359.33 | 444.5 | 540 |
| document_chars | 100 | 626 | 1699.0 | 2180.5 | 2100.35 | 2563.0 | 3153 |
| summary_words | 1600 | 5 | 49.0 | 61.0 | 62.99 | 76.0 | 133 |
| summary_chars | 1600 | 35 | 268.75 | 338.0 | 342.82 | 409.0 | 718 |
| reference_words | 1100 | 15 | 28.0 | 35.0 | 39.05 | 47.0 | 133 |

Summary words by system:

| system | n | min | median | mean | max |
|---|---|---|---|---|---|
| M0 | 100 | 43 | 84.5 | 83.98 | 133 |
| M1 | 100 | 51 | 77.5 | 78.16 | 116 |
| M2 | 100 | 41 | 72.0 | 71.65 | 104 |
| M5 | 100 | 43 | 85.0 | 86.18 | 129 |
| M8 | 100 | 35 | 56.0 | 57.65 | 106 |
| M9 | 100 | 41 | 61.0 | 61.38 | 98 |
| M10 | 100 | 30 | 48.0 | 52.22 | 95 |
| M11 | 100 | 27 | 67.5 | 69.37 | 101 |
| M12 | 100 | 38 | 64.5 | 64.47 | 107 |
| M13 | 100 | 36 | 62.5 | 62.27 | 92 |
| M14 | 100 | 28 | 51.5 | 54.55 | 94 |
| M15 | 100 | 35 | 59.0 | 61.44 | 100 |
| M17 | 100 | 21 | 48.0 | 52.1 | 91 |
| M20 | 100 | 5 | 39.0 | 44.05 | 85 |
| M22 | 100 | 42 | 53.0 | 55.4 | 92 |
| M23 | 100 | 22 | 50.5 | 52.97 | 94 |

## References vs. original highlights

First reference contains all story highlights: 87 of 100 documents. Checks the README statement that each article has its original CNN/DM reference plus 10 crowd-written references (compared on letters and digits only, ignoring case, whitespace and punctuation).

## Validation

**PASSED** (14/14 checks)

| check | status |
|---|---|
| record_counts_match_documentation | pass |
| all_raw_lines_accounted_for | pass |
| required_fields_present | pass |
| no_missing_ratings | pass |
| ratings_within_documented_scale | pass |
| every_annotation_has_all_dimensions | pass |
| expert_annotators_per_summary_consistent | pass |
| crowd_annotators_per_summary_consistent | pass |
| no_duplicate_record_keys | pass |
| every_record_has_a_document | pass |
| every_document_has_text | pass |
| documents_have_equal_system_coverage | pass |
| preprocessing_reproducible | pass |
| source_data_integrity | pass |
