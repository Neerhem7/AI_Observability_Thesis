# SummEval raw structure

Source file: `model_annotations.aligned.jsonl` from https://storage.googleapis.com/sfr-summarization-repo-research/model_annotations.aligned.jsonl
Retrieved: 2026-12-13T06:33:14.862684+00:00 · SHA-256 `f0d4166e0cdeb439b387c4449634b067b7e9f721b9ef4c2b722f6b7550d3d6ab` · MD5 (base64) `AaTN3afelE3R1rBNphjvRQ==`, published `AaTN3afelE3R1rBNphjvRQ==`

Lines: 1600 · parse errors: 0

| field | present in | types | list lengths | item keys | item value types |
|---|---|---|---|---|---|
| decoded | 1600 | {"str": 1600} |  |  |  |
| expert_annotations | 1600 | {"list": 1600} | {"3": 1600} | coherence,consistency,fluency,relevance | {"int": 19200} |
| filepath | 1600 | {"str": 1600} |  |  |  |
| id | 1600 | {"str": 1600} |  |  |  |
| model_id | 1600 | {"str": 1600} |  |  |  |
| references | 1600 | {"list": 1600} | {"11": 1600} |  | {"str": 17600} |
| turker_annotations | 1600 | {"list": 1600} | {"5": 1600} | coherence,consistency,fluency,relevance | {"int": 32000} |

One line = one system summary of one article. `expert_annotations` and `turker_annotations` are unnamed lists of rating objects (no annotator ids). `references` holds the article's reference summaries. Article text is not in the file; it comes from the CNN/DailyMail story at `filepath`.

## Truncated first record

```json
{
  "id": "dm-test-8764fb95bfad8ee849274873a92fb8d6b400eee2",
  "decoded": "paul merson was brought on with only seven minutes remaining in his team 's 0-0 draw with burnley . andros townsend scored the tottenham midfielder in the 89th  ...",
  "expert_annotations": [
    {
      "coherence": 2,
      "consistency": 1,
      "fluency": 4,
      "relevance": 2
    },
    {
      "coherence": 1,
      "consistency": 1,
      "fluency": 2,
      "relevance": 1
    },
    {
      "coherence": 1,
      "consistency": 1,
      "fluency": 3,
      "relevance": 2
    }
  ],
  "turker_annotations": [
    {
      "coherence": 3,
      "consistency": 3,
      "fluency": 4,
      "relevance": 3
    },
    {
      "coherence": 3,
      "consistency": 3,
      "fluency": 4,
      "relevance": 3
    },
    {
      "coherence": 3,
      "consistency": 3,
      "fluency": 4,
      "relevance": 3
    },
    "..."
  ],
  "references": [
    "Andros Townsend an 83rd minute sub in Tottenham's draw with Burnley. He was unable to find a winner as the game ended without a goal. Townsend had clashed with  ...",
    "Sports columnist Paul Merson and Andros Townsend are in the midst of a twitter feud. Merson started it when Townsend was called up and wrote something disparagi ...",
    "Merson is angered by the statement made by Townsend in his Sky Sports column. Merson threw a dig at Townsend after scoring his last game.",
    "..."
  ],
  "model_id": "M11",
  "filepath": "cnndm/dailymail/stories/8764fb95bfad8ee849274873a92fb8d6b400eee2.story"
}
```
