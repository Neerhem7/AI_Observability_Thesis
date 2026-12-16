# Hybrid evaluation protocol (RQ2, RQ3, RQ4)

**No performance claims can be made until real responses, telemetry and human annotations exist.** This protocol is fixed *before* any data exists. Any later change has to be recorded together with its reason.

## Eligible set

- A response is eligible when:
  - the request succeeded;
  - it has a real (non-simulated) telemetry record;
  - it has an adjudicated label whose status is `single_annotation`, `agreed` or `adjudicated` and whose decision is not `not_assessable`.
- **All three detectors use exactly the same eligible responses.** A response whose operational features are null (for example, missing usage) stays in the set. Nulls are handled by train-fitted imputation plus missing-indicators, identically for every family. It is not dropped from one family only.
- Failed requests and timeouts are reported as reliability outcomes, by error kind and attempt count. They are not hallucination examples.

## Splits

- The pilot partitions from `plan_pilot` are source-grouped (identical-context groups) and stratified by task × corpus: train 0.6, validation 0.2, test 0.2.
- All responses of one source stay in one partition.
- Official RAGTruth test sources are not used. The pilot test partition is never used for any choice.

## Fitting, selection and thresholds

1. **Preprocessing is fit on train only:** median imputation, missing-indicators and standardisation.
2. **Models:** the 7C classes reused per task and family. These are logistic regression over the C grid × class weight, plus the best single-feature rule chosen on train. Fixed hyperparameter grids are taken from the config.
3. **Model and hyperparameter selection:** by validation AP only.
4. **Threshold:**
   - the validation precision-target threshold (0.90, falling back to the threshold with maximum precision), as in 7C;
   - the validation-F1 threshold, reported as a second operating point.
5. **The test partition is scored once**, with the frozen model and thresholds.

## Metrics

- **Primary:** average precision (AP), per task and per family, reported with the prevalence.
- **Secondary:** precision, recall, F1, specificity and false-positive rate at both thresholds; ROC-AUC; confusion matrices.
- **Uncertainty:** a source-level bootstrap with 1000 resamples (all responses of a source resampled together), giving 95 % percentile CIs.
- **Paired comparisons:** on the same bootstrap resamples, ΔAP for hybrid − quality, hybrid − operational and quality − operational, with CIs. A difference is called supported only if its CI excludes 0. With pilot sample sizes, a CI that includes 0 is reported as inconclusive, not as "no difference".

## Subgroups and RQ4

- Per-task results are primary, because the tasks have different signals and prevalences.
- **Per-model analysis.** If more than one model is used, report per-model AP. The 7C generator-prior diagnostic is also reported: AP of a model-identity-only score. This checks whether operational signals only re-encode model identity, which matters because latency and token counts differ systematically between models.
- **Controlled failure scenarios.** A controlled-perturbation arm (for example, a reduced `max_output_tokens`, or injected retries or timeouts) is a separate, pre-registered experiment. Its results are never pooled with the natural pilot.

## Sample-size caveat

- With 60 sources per task, the pilot test partition is 12 sources per task. At about 20–60 % prevalence that is only a handful of positives.
- The pilot therefore validates the pipeline and estimates prevalence, annotation agreement and telemetry variance. It is **not** powered for detector comparisons.
- The main experiment size should be set from the pilot's prevalence and variance, before any test partition is scored.

## Amendment 01: single human annotator (2026-12-16)

The real pilot `hybrid_real_pilot_20261215T234144Z_61163c` uses a **single-human-annotator design**. It is recorded in `results/annotation/<run>/annotation_protocol_amendment_01.json` and explained in [milestone_7o_single_annotator_ai_proposals_report.md](milestone_7o_single_annotator_ai_proposals_report.md).

- The pilot does **not** estimate annotation agreement. No Cohen's κ is computed and no inter-annotator reliability is claimed. The sample-size caveat above otherwise stands.
- The labels for evaluation are the primary human's locked records: 7D status `single_annotation`, unless a separate human adjudication is made later.
- AI proposals are never labels and never an evaluation target.
