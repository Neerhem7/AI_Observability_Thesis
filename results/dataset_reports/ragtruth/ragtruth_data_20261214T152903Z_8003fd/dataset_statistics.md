# RAGTruth dataset statistics

Sources: **2965**, responses: **17790**, spans: **14289**, excluded raw lines: **0**.

Derived response labels: positive 7664, negative 10126, undetermined 0; responses with >1 span: 3526.

## Reproduction of the official README statistics

Cells: official / observed. Task rows: instances, responses, hallucinated responses, spans; model rows: hallucinated responses, spans.

| row | official | observed | match |
|---|---|---|---|
| Summarization(CNN/DM) | 628 / 3768 / 1165 / 1474 | 628 / 3768 / 1165 / 1474 | yes |
| Summarization(Recent News) | 315 / 1890 / 521 / 598 | 315 / 1890 / 521 / 598 | yes |
| Question Answering | 989 / 5934 / 1724 / 2927 | 989 / 5934 / 1724 / 2927 | yes |
| Data-to-text | 1033 / 6198 / 4254 / 9290 | 1033 / 6198 / 4254 / 9290 | yes |
| Overall | 2965 / 17790 / 7664 / 14289 | 2965 / 17790 / 7664 / 14289 | yes |
| gpt-3.5-turbo-0613 | 401 / 533 | 401 / 533 | yes |
| gpt-4-0613 | 406 / 485 | 406 / 485 | yes |
| llama-2-7b-chat | 1832 / 3302 | 1832 / 3302 | yes |
| llama-2-13b-chat | 1677 / 3799 | 1677 / 3799 | yes |
| llama-2-70b-chat | 1395 / 2608 | 1395 / 2608 | yes |
| mistral-7B-instruct | 1953 / 3562 | 1953 / 3562 | yes |

## Responses by split

| group | responses | positive | negative | rate | spans | pos. excl. implicit_true | quality good | rate (good only) |
|---|---|---|---|---|---|---|---|---|
| test | 2700 | 943 | 1757 | 0.3493 | 1533 | 894 | 2675 | 0.3525 |
| train | 15090 | 6721 | 8369 | 0.4454 | 12756 | 6116 | 14942 | 0.4483 |

## Responses by task

| group | responses | positive | negative | rate | spans | pos. excl. implicit_true | quality good | rate (good only) |
|---|---|---|---|---|---|---|---|---|
| Data2txt | 6198 | 4254 | 1944 | 0.6864 | 9290 | 4101 | 6195 | 0.6862 |
| QA | 5934 | 1724 | 4210 | 0.2905 | 2927 | 1333 | 5767 | 0.2958 |
| Summary | 5658 | 1686 | 3972 | 0.298 | 2072 | 1576 | 5655 | 0.2978 |

## Responses by task and origin

| group | responses | positive | negative | rate | spans | pos. excl. implicit_true | quality good | rate (good only) |
|---|---|---|---|---|---|---|---|---|
| Data2txt/Yelp | 6198 | 4254 | 1944 | 0.6864 | 9290 | 4101 | 6195 | 0.6862 |
| QA/MARCO | 5934 | 1724 | 4210 | 0.2905 | 2927 | 1333 | 5767 | 0.2958 |
| Summary/CNN/DM | 3768 | 1165 | 2603 | 0.3092 | 1474 | 1094 | 3766 | 0.3088 |
| Summary/Recent News | 1890 | 521 | 1369 | 0.2757 | 598 | 482 | 1889 | 0.2758 |

## Responses by model

| group | responses | positive | negative | rate | spans | pos. excl. implicit_true | quality good | rate (good only) |
|---|---|---|---|---|---|---|---|---|
| gpt-3.5-turbo-0613 | 2965 | 401 | 2564 | 0.1352 | 533 | 336 | 2906 | 0.138 |
| gpt-4-0613 | 2965 | 406 | 2559 | 0.1369 | 485 | 366 | 2937 | 0.1382 |
| llama-2-13b-chat | 2965 | 1677 | 1288 | 0.5656 | 3799 | 1545 | 2959 | 0.5654 |
| llama-2-70b-chat | 2965 | 1395 | 1570 | 0.4705 | 2608 | 1256 | 2958 | 0.4709 |
| llama-2-7b-chat | 2965 | 1832 | 1133 | 0.6179 | 3302 | 1685 | 2946 | 0.6171 |
| mistral-7B-instruct | 2965 | 1953 | 1012 | 0.6587 | 3562 | 1822 | 2911 | 0.6699 |

## Responses by split and task

| group | responses | positive | negative | rate | spans | pos. excl. implicit_true | quality good | rate (good only) |
|---|---|---|---|---|---|---|---|---|
| test/Data2txt | 900 | 579 | 321 | 0.6433 | 1054 | 564 | 900 | 0.6433 |
| test/QA | 900 | 160 | 740 | 0.1778 | 235 | 134 | 875 | 0.1829 |
| test/Summary | 900 | 204 | 696 | 0.2267 | 244 | 196 | 900 | 0.2267 |
| train/Data2txt | 5298 | 3675 | 1623 | 0.6937 | 8236 | 3537 | 5295 | 0.6935 |
| train/QA | 5034 | 1564 | 3470 | 0.3107 | 2692 | 1199 | 4892 | 0.316 |
| train/Summary | 4758 | 1482 | 3276 | 0.3115 | 1828 | 1380 | 4755 | 0.3113 |

## Responses by quality

| group | responses | positive | negative | rate | spans | pos. excl. implicit_true | quality good | rate (good only) |
|---|---|---|---|---|---|---|---|---|
| good | 17617 | 7641 | 9976 | 0.4337 | 14226 | 6991 | 17617 | 0.4337 |
| incorrect_refusal | 144 | 1 | 143 | 0.0069 | 1 | 1 | 0 |  |
| truncated | 29 | 22 | 7 | 0.7586 | 62 | 18 | 0 |  |

## Spans by label type

| label_type | spans |
|---|---|
| Evident Baseless Info | 6237 |
| Evident Conflict | 5324 |
| Subtle Baseless Info | 2527 |
| Subtle Conflict | 201 |

## Spans by task and label type

| task | Evident Baseless Info | Evident Conflict | Subtle Baseless Info | Subtle Conflict |
|---|---|---|---|---|
| Data2txt | 3618 | 4174 | 1435 | 63 |
| QA | 1562 | 423 | 893 | 49 |
| Summary | 1057 | 727 | 199 | 89 |

## Spans per response

| group | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8+ |
|---|---|---|---|---|---|---|---|---|---|
| Data2txt | 1944 | 1703 | 1224 | 677 | 349 | 175 | 78 | 26 | 22 |
| QA | 4210 | 1054 | 392 | 145 | 73 | 29 | 14 | 12 | 5 |
| Summary | 3972 | 1381 | 247 | 41 | 11 | 6 | 0 | 0 | 0 |
| all | 10126 | 4138 | 1863 | 863 | 433 | 210 | 92 | 38 | 27 |

## Lengths

chars = Unicode code points; words = whitespace-separated tokens. Context = QA passages string, Summary article, Data2txt structured data serialised with json.dumps (the prompt embeds a Python-dict rendering, so prompt length is reported separately). Paper Table 2 lengths use a different (unstated) unit and are not compared.

**span_length_chars**

| group | n | mean | median | p95 | max |
|---|---|---|---|---|---|
| Data2txt | 9290 | 32.14 | 24.0 | 85.55 | 343.0 |
| QA | 2927 | 115.17 | 80.0 | 314.7 | 1441.0 |
| Summary | 2072 | 58.28 | 46.0 | 142.0 | 876.0 |
| all | 14289 | 52.94 | 32.0 | 154.0 | 1441.0 |

**span_length_words**

| group | n | mean | median | p95 | max |
|---|---|---|---|---|---|
| Data2txt | 9290 | 5.3 | 4.0 | 14.0 | 54.0 |
| QA | 2927 | 19.4 | 14.0 | 54.0 | 256.0 |
| Summary | 2072 | 9.61 | 8.0 | 23.0 | 128.0 |
| all | 14289 | 8.81 | 5.0 | 25.0 | 256.0 |

**response_length_chars**

| group | n | mean | median | p95 | max |
|---|---|---|---|---|---|
| Data2txt | 6198 | 999.36 | 914.0 | 1529.0 | 2053.0 |
| QA | 5934 | 686.54 | 646.0 | 1329.0 | 2338.0 |
| Summary | 5658 | 693.3 | 618.5 | 1330.0 | 4007.0 |
| all | 17790 | 797.68 | 758.5 | 1448.0 | 4007.0 |

**response_length_words**

| group | n | mean | median | p95 | max |
|---|---|---|---|---|---|
| Data2txt | 6198 | 158.99 | 145.0 | 244.0 | 369.0 |
| QA | 5934 | 118.83 | 112.0 | 231.0 | 381.0 |
| Summary | 5658 | 111.87 | 100.0 | 213.0 | 632.0 |
| all | 17790 | 130.61 | 124.0 | 234.0 | 632.0 |

**context_length_chars**

| group | n | mean | median | p95 | max |
|---|---|---|---|---|---|
| Data2txt | 1033 | 2436.73 | 2251.0 | 3946.0 | 7628.0 |
| QA | 989 | 1347.59 | 1228.0 | 2053.6 | 2804.0 |
| Summary | 943 | 3317.75 | 2545.0 | 7319.9 | 10664.0 |
| all | 2965 | 2353.64 | 1983.0 | 5310.2 | 10664.0 |

**context_length_words**

| group | n | mean | median | p95 | max |
|---|---|---|---|---|---|
| Data2txt | 1033 | 353.96 | 319.0 | 620.4 | 1253.0 |
| QA | 989 | 235.8 | 217.0 | 365.0 | 498.0 |
| Summary | 943 | 554.7 | 428.0 | 1252.3 | 1749.0 |
| all | 2965 | 378.39 | 317.0 | 905.0 | 1749.0 |

**prompt_length_chars**

| group | n | mean | median | p95 | max |
|---|---|---|---|---|---|
| Data2txt | 1033 | 2758.99 | 2573.0 | 4266.8 | 7949.0 |
| QA | 989 | 1671.0 | 1549.0 | 2382.6 | 3113.0 |
| Summary | 943 | 3372.29 | 2600.0 | 7374.9 | 10719.0 |
| all | 2965 | 2591.14 | 2234.0 | 5498.2 | 10719.0 |

## Missing values

| field | count |
|---|---|
| response.temperature_null | 0 |
| response.response_blank | 0 |
| span.meta_null | 89 |
| span.meta_blank | 0 |
| span.implicit_true_null | 0 |
| span.due_to_null_null | 0 |
| source.prompt_blank | 0 |
| source.context_blank | 0 |
| source.split_undetermined | 0 |

Data2txt top-level fields with null values: {"hours": 148}

## Response integrity flags

| flag | responses |
|---|---|
| span_text_occurs_multiple_times | 180 |
| overlapping_spans | 115 |
| meta_header_disagrees_with_label_type | 86 |
| duplicate_spans | 53 |

## Exclusions

None.

## Span integrity (summary)

Convention: zero-based, end exclusive (response[start:end] == text), Unicode code points (Python str indices); conventions matching all spans: ['zero_based_end_exclusive_codepoints', 'zero_based_end_exclusive_utf16_units'].

| check | count |
|---|---|
| responses_with_overlapping_spans | 115 |
| responses_with_duplicate_spans | 53 |
| spans_total | 14289 |
| in_range | 14289 |
| text_matches | 14289 |
| spans_overlapping_another | 249 |
| implicit_true_spans | 1928 |
| text_occurs_more_than_once_in_response | 269 |
| meta_missing | 89 |
| due_to_null_spans | 1642 |
| spans_exactly_duplicated | 120 |

Overlap pairs: {"partial": 5, "nested": 61, "identical_offsets_same_type": 63, "identical_offsets_different_type": 1}; duplicate pairs differ in: {"fully_identical": 24, "implicit_true": 38, "meta,implicit_true": 1}

## Split integrity (summary)

| split | sources | responses | sources by task |
|---|---|---|---|
| test | 450 | 2700 | {'Summary': 150, 'Data2txt': 150, 'QA': 150} |
| train | 2515 | 15090 | {'Summary': 793, 'Data2txt': 883, 'QA': 839} |

Paper test design reproduced: True. Sources with mixed response splits: 0. Near-duplicate source pairs: 20 (cross-split: 3).

## Cross-split content duplicates

| key | duplicate groups | sources in groups | cross-split groups |
|---|---|---|---|
| prompt | 1 | 2 | 0 |
| source_info | 1 | 2 | 0 |
| summary_article | 1 | 2 | 0 |
| d2t_business | 1 | 2 | 0 |
| qa_question | 0 | 0 | 0 |
| qa_passages | 0 | 0 | 0 |

Identical responses: 5 groups (243 responses; cross-split groups 1; conflicting derived label 0).
