# RAGTruth raw data inspection

Source: https://github.com/ParticleMedia/RAGTruth @ a7e058e092713a9fe080ca36b50e23b9f8bd0f5d (release v1.1)

## source_info.jsonl

Lines: 2965; parse errors: none

Key sets: `prompt,source,source_id,source_info,task_type` x2965

| field | types |
|---|---|
| source_id | str: 2965 |
| task_type | str: 2965 |
| source | str: 2965 |
| source_info | str: 943, dict: 2022 |
| prompt | str: 2965 |

- **task_type**: Data2txt (1033), QA (989), Summary (943)
- **source**: Yelp (1033), MARCO (989), CNN/DM (628), Recent News (315)

**source_info_shape_by_task**

```
{
 "Summary": {
  "str": 943
 },
 "Data2txt": {
  "dict:address,attributes,business_stars,categories,city,hours,name,review_info,state": 1033
 },
 "QA": {
  "dict:passages,question": 989
 }
}
```

## response.jsonl

Lines: 17790; parse errors: none

Key sets: `id,labels,model,quality,response,source_id,split,temperature` x17790

| field | types |
|---|---|
| id | str: 17790 |
| source_id | str: 17790 |
| model | str: 17790 |
| temperature | float: 17790 |
| labels | list: 17790 |
| split | str: 17790 |
| quality | str: 17790 |
| response | str: 17790 |

- **model**: gpt-4-0613 (2965), gpt-3.5-turbo-0613 (2965), mistral-7B-instruct (2965), llama-2-7b-chat (2965), llama-2-13b-chat (2965), llama-2-70b-chat (2965)
- **temperature**: 0.7 (10089), 1.0 (3601), 0.775 (1610), 0.85 (1478), 0.925 (1012)
- **split**: train (15090), test (2700)
- **quality**: good (17617), incorrect_refusal (144), truncated (29)

**label_entry_key_sets**

```
{
 "due_to_null,end,implicit_true,label_type,meta,start,text": 14289
}
```

**label_entry_field_types**

```
{
 "start": {
  "int": 14289
 },
 "end": {
  "int": 14289
 },
 "text": {
  "str": 14289
 },
 "meta": {
  "str": 14200,
  "null": 89
 },
 "label_type": {
  "str": 14289
 },
 "implicit_true": {
  "bool": 14289
 },
 "due_to_null": {
  "bool": 14289
 }
}
```

**label_entry_values**

```
{
 "label_type": {
  "'Evident Baseless Info'": 6237,
  "'Evident Conflict'": 5324,
  "'Subtle Baseless Info'": 2527,
  "'Subtle Conflict'": 201
 },
 "due_to_null": {
  "False": 12647,
  "True": 1642
 },
 "implicit_true": {
  "False": 12361,
  "True": 1928
 }
}
```
