"""Pydantic schemas shared across experiments.

Design notes
------------
* Dataset records are task-specific (QASPER, SummEval and RAGTruth are
  different tasks) but share a small common base.
* ``ObservabilityRecord`` is the one schema shared by *all* experiments.
  Most signals are optional because not every dataset/experiment provides them.
* Evaluation results are stored in long format (one metric per row) so each
  dataset keeps its own metrics; see ``src.evaluation.TASK_METRICS``.
* Unknown fields are rejected (``extra="forbid"``) so typos in field names
  surface immediately instead of silently producing incomplete records.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now() -> datetime:
    """Timezone-aware current UTC time (used as the default timestamp)."""
    return datetime.now(timezone.utc)


class StrictModel(BaseModel):
    """Base model: rejects unknown fields, validates on assignment."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        protected_namespaces=(),  # allow field names such as ``model_name``
    )


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------
class DatasetName(str, Enum):
    QASPER = "qasper"
    SUMMEVAL = "summeval"
    RAGTRUTH = "ragtruth"


class ApplicationStatus(str, Enum):
    """Outcome of a single application call, from the application's view."""

    SUCCESS = "success"
    ERROR = "error"          # exception / API failure
    TIMEOUT = "timeout"
    INVALID_OUTPUT = "invalid_output"  # call succeeded but output unusable (e.g. unparseable)
    SKIPPED = "skipped"


# ---------------------------------------------------------------------------
# Dataset records (task-specific)
class ResponseOrigin(str, Enum):
    """Where the answer text in a QA record comes from."""

    MODEL_GENERATED = "model_generated"
    # A copy of a model response modified by the fault-injection framework
    # (e.g. an inserted unsupported claim). Never presented as model output.
    SYNTHETIC_POST_GENERATION_MODIFICATION = "synthetic_post_generation_modification"


# ---------------------------------------------------------------------------
class DatasetRecord(StrictModel):
    """Fields common to every dataset record."""

    dataset_name: DatasetName
    sample_id: str = Field(min_length=1)
    split: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class QasperAnswer(StrictModel):
    """One annotator's answer to a QASPER question.

    The raw annotation fields (``unanswerable``, ``extractive_spans``,
    ``yes_no``, ``free_form_answer``, ``evidence``, ``highlighted_evidence``)
    are kept verbatim. ``answer_type`` and ``answer_text`` are *derived*
    (see ``src.data.qasper_preprocessing.derive_answer_type``).
    """

    annotation_id: str | None = None
    worker_id: str | None = None
    # Derived: extractive | abstractive | yes_no | unanswerable, or None when the
    # annotation contains no answer at all (never guessed).
    answer_type: str | None = None
    # Derived reference string, following the official QASPER evaluator.
    answer_text: str | None = None
    free_form_answer: str | None = None
    extractive_spans: list[str] = Field(default_factory=list)
    yes_no: bool | None = None
    unanswerable: bool = False
    evidence: list[str] = Field(default_factory=list)
    highlighted_evidence: list[str] = Field(default_factory=list)


class QasperSection(StrictModel):
    """One section of a QASPER paper's full text.

    Stored as an ordered list (not a dict) because section names can repeat
    or be missing in the source data.
    """

    section_name: str | None = None
    paragraphs: list[str] = Field(default_factory=list)


class QasperFigure(StrictModel):
    """A figure/table caption. Evidence strings starting with "FLOAT SELECTED"
    refer to these captions rather than to full-text paragraphs."""

    caption: str | None = None
    file: str | None = None


class QasperPaper(StrictModel):
    """Paper-level QASPER data (stored once per paper, not once per question)."""

    paper_id: str = Field(min_length=1)
    split: str | None = None
    title: str | None = None
    abstract: str | None = None
    full_text: list[QasperSection] | None = None
    figures_and_tables: list[QasperFigure] = Field(default_factory=list)
    question_ids: list[str] = Field(default_factory=list)


class QasperRecord(DatasetRecord):
    """A question about a scientific paper, with annotated answers and evidence.

    ``sample_id`` equals ``question_id`` so predictions can be scored with the
    official evaluator, which keys predictions by question ID.
    """

    dataset_name: DatasetName = DatasetName.QASPER
    paper_id: str
    title: str | None = None
    abstract: str | None = None
    question_id: str
    question: str
    answers: list[QasperAnswer] = Field(default_factory=list)
    # Ordered sections of the paper. None in the processed question files, where
    # the full text is kept once per paper (see QasperPaper); filled by the loader.
    full_text: list[QasperSection] | None = None
    figures_and_tables: list[QasperFigure] = Field(default_factory=list)


class SummEvalRecord(DatasetRecord):
    """A system-generated summary with human quality judgements."""

    dataset_name: DatasetName = DatasetName.SUMMEVAL
    document_id: str
    system_id: str
    source_text: str | None = None
    summary: str
    reference_summaries: list[str] = Field(default_factory=list)
    # Human scores per dimension (coherence, consistency, fluency, relevance),
    # e.g. averaged expert annotations. Kept as a dict: dimensions are data-driven.
    # NOTE: legacy placeholder for the generic loader interface (src/data_loader.py).
    # The SummEval pipeline (src/data/summeval_*.py) uses the schemas below, which
    # keep every individual annotation instead of averages.
    human_scores: dict[str, float] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# SummEval (Milestone 6A): processed schemas, separate from QASPER's
# ---------------------------------------------------------------------------
class SummEvalAnnotatorGroup(str, Enum):
    EXPERT = "expert"   # raw field "expert_annotations"
    CROWD = "crowd"     # raw field "turker_annotations" (Amazon Mechanical Turk)


class SummEvalAnnotation(StrictModel):
    """One annotator's ratings of one summary, exactly as in the raw file.

    The raw data gives no annotator identifiers: annotations are an unnamed
    list per summary. ``annotator_position`` is the 0-based position in that
    list. ``annotator_id`` stays null because the source does not provide one;
    the position is NOT documented as identifying the same person across summaries.
    """

    annotator_group: SummEvalAnnotatorGroup
    annotator_position: int = Field(ge=0)
    annotator_id: str | None = None
    # dimension -> integer rating, or null when the raw value is missing.
    ratings: dict[str, int | None]


class SummEvalDocument(StrictModel):
    """One CNN/DailyMail source article with its reference summaries."""

    dataset_name: DatasetName = DatasetName.SUMMEVAL
    document_id: str = Field(min_length=1)           # raw "id", e.g. "dm-test-<sha1>"
    source_partition: str                            # e.g. "cnn_dailymail_test" (from the id)
    news_source: str                                 # "cnn" | "dailymail" (from filepath)
    story_filepath: str                              # raw "filepath"
    # Article text built from the original story file with the official
    # pair_data.py logic (highlights removed, lines stripped and joined by " ").
    text: str | None = None
    text_sha256: str | None = None
    # Raw "references", verbatim and in raw order (1 original CNN/DM + 10 crowd-written).
    references: list[str] = Field(default_factory=list)
    num_summaries: int = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SummEvalSummaryRecord(StrictModel):
    """One system summary of one document with all individual human ratings."""

    dataset_name: DatasetName = DatasetName.SUMMEVAL
    record_id: str = Field(min_length=1)             # "<document_id>::<system_id>"
    document_id: str = Field(min_length=1)
    system_id: str = Field(min_length=1)             # raw "model_id", e.g. "M11"
    summary: str                                     # raw "decoded", verbatim
    source_partition: str
    expert_annotations: list[SummEvalAnnotation] = Field(default_factory=list)
    crowd_annotations: list[SummEvalAnnotation] = Field(default_factory=list)
    raw_line_number: int = Field(ge=1)               # 1-based line in the raw JSONL
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_groups(self) -> "SummEvalSummaryRecord":
        for group, anns in (
            (SummEvalAnnotatorGroup.EXPERT, self.expert_annotations),
            (SummEvalAnnotatorGroup.CROWD, self.crowd_annotations),
        ):
            if any(a.annotator_group != group for a in anns):
                raise ValueError(f"{group.value} list contains annotations of another group")
            if [a.annotator_position for a in anns] != list(range(len(anns))):
                raise ValueError(f"{group.value} annotator positions must be 0..n-1 in order")
        return self


class SummEvalSummaryEvaluation(StrictModel):
    """Automatic metric scores of one SummEval summary, plus derived human aggregates
    (Milestone 6B). Offline evaluation only: none of these values is a runtime
    observability signal or a detector feature."""

    evaluation_id: str = Field(min_length=1)
    record_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    system_id: str = Field(min_length=1)
    # metric name -> score; None = not computable / not computed (never imputed)
    metrics: dict[str, float | None]
    # metric name -> reference indices used (into SummEvalDocument.references) or "source"
    references_used: dict[str, list[int] | str]
    # "<group>_<dimension>_<mean|median|n>" -> value; derived, individual ratings unchanged
    human_aggregates: dict[str, float | int | None]
    flags: dict[str, Any] = Field(default_factory=dict)


class SummEvalDegradationType(str, Enum):
    """Controlled summary degradations (Milestone 6C; src/faults/summeval/).

    A label names the transformation that was applied. It is NOT an
    independently verified human quality judgement.
    """

    NONE = "none"                                  # unmodified original summary
    INFORMATION_OMISSION = "information_omission"  # A: a sentence removed
    CONTRADICTION = "contradiction"                # B: a source-supported fact contradicted
    IRRELEVANT_INSERTION = "irrelevant_insertion"  # C: a sentence from another article inserted
    REPETITION = "repetition"                      # D: a sentence duplicated
    TRUNCATION = "truncation"                      # E: the ending removed


class SummEvalDegradationCase(StrictModel):
    """One SummEval controlled case: an unmodified original or one degraded COPY.

    Ground truth is kept in separate fields:
    * ``degradation_type`` / ``injection_label``: the transformation applied
      (``label_source = controlled_transformation``). It does not prove that the
      modified summary is objectively worse.
    * Original human ratings are NOT stored here. ``human_ratings_apply`` is True
      only for unmodified originals, and their ratings stay in the processed
      SummEval file under ``original_record_id``. Degraded copies have no human
      rating.
    * ``quality_evaluation`` stays None until an actual evaluation is run.
    """

    case_id: str = Field(min_length=1)
    original_case_id: str = Field(min_length=1)
    fault_run_id: str = Field(min_length=1)
    dataset_name: DatasetName = DatasetName.SUMMEVAL
    split: str
    document_id: str = Field(min_length=1)
    system_id: str = Field(min_length=1)
    original_record_id: str = Field(min_length=1)
    is_degraded: bool
    degradation_type: SummEvalDegradationType
    injection_label: SummEvalDegradationType
    label_source: str = "controlled_transformation"
    label_semantics: str = (
        "describes the transformation applied to a copy of the summary; not an "
        "independently verified human quality judgement"
    )
    human_ratings_apply: bool
    transformation_method: str | None = None
    original_summary: str
    modified_summary: str
    original_sha256: str = Field(min_length=64, max_length=64)
    modified_sha256: str = Field(min_length=64, max_length=64)
    injected_content: list[str] = Field(default_factory=list)   # text added (C, D) or substituted (B)
    removed_content: list[str] = Field(default_factory=list)    # text removed (A, E) or replaced (B)
    transformation_metadata: dict[str, Any] = Field(default_factory=dict)
    quality_evaluation: dict[str, Any] | None = None
    random_seed: int
    framework_version: str
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _check(self) -> "SummEvalDegradationCase":
        if self.injection_label != self.degradation_type:
            raise ValueError("injection_label must equal degradation_type")
        if self.label_source != "controlled_transformation":
            raise ValueError("labels may only come from the controlled transformation process")
        if self.is_degraded != (self.degradation_type != SummEvalDegradationType.NONE):
            raise ValueError("is_degraded must be True exactly when a degradation type is set")
        if self.is_degraded:
            if self.human_ratings_apply:
                raise ValueError("original human ratings never apply to a degraded summary")
            if self.modified_summary == self.original_summary:
                raise ValueError("a degraded case must differ from its original")
            if self.case_id == self.original_case_id or not self.transformation_method:
                raise ValueError("a degraded case needs its own id and a transformation method")
        else:
            if (self.modified_summary != self.original_summary or self.injected_content
                    or self.removed_content or self.case_id != self.original_case_id):
                raise ValueError("an original case cannot carry a transformation")
            if not self.human_ratings_apply:
                raise ValueError("original summaries keep their (externally stored) human ratings")
        return self


class SummEvalExcludedTransformation(StrictModel):
    """An (original summary, degradation type) pair that could not be transformed reliably."""

    fault_run_id: str
    split: str
    document_id: str
    system_id: str
    original_record_id: str
    degradation_type: SummEvalDegradationType
    reason: str
    details: dict[str, Any] = Field(default_factory=dict)


class SummEvalOperationalSignals(StrictModel):
    """Operational telemetry interface for FUTURE real summarisation runs (Milestone 6D).

    SummEval has no generation telemetry (latency, tokens, cost, retries), so for
    the SummEval cases every field stays None and ``telemetry_source`` is
    ``"not_available"``. Values may only be set together with
    ``telemetry_source="real_inference"``; they are never invented, and the
    run time of a controlled transformation is not generation latency.
    """

    telemetry_source: str = "not_available"          # "not_available" | "real_inference"
    latency_ms: float | None = Field(default=None, ge=0)
    attempts: int | None = Field(default=None, ge=1)
    request_success: bool | None = None
    error_type: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    estimated_cost: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check_source(self) -> "SummEvalOperationalSignals":
        if self.telemetry_source not in ("not_available", "real_inference"):
            raise ValueError("telemetry_source must be 'not_available' or 'real_inference'")
        values = [self.latency_ms, self.attempts, self.request_success, self.error_type, self.input_tokens,
                  self.output_tokens, self.estimated_cost]
        if self.telemetry_source == "not_available" and any(v is not None for v in values):
            raise ValueError("operational values require telemetry_source='real_inference' (never invented)")
        return self


class SummEvalExclusion(StrictModel):
    """A raw line that was not converted, and why."""

    raw_line_number: int = Field(ge=1)
    record_key: str | None = None
    reason: str


class HallucinationSpan(StrictModel):
    """An annotated hallucinated span inside a RAGTruth response."""

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str | None = None
    label_type: str | None = None  # e.g. "Evident Conflict", "Subtle Baseless Info"

    @model_validator(mode="after")
    def _check_bounds(self) -> "HallucinationSpan":
        if self.end < self.start:
            raise ValueError("span end must be >= start")
        return self


class RAGTruthRecord(DatasetRecord):
    """A RAG response with span-level hallucination annotations."""

    dataset_name: DatasetName = DatasetName.RAGTRUTH
    source_id: str
    task_type: str | None = None  # QA | Summary | Data2txt
    prompt: str | None = None
    context: str | None = None
    response: str
    generator_model: str | None = None  # model that produced the response in the dataset
    hallucination_spans: list[HallucinationSpan] = Field(default_factory=list)

    @property
    def has_hallucination(self) -> bool:
        """Response-level label derived from span annotations."""
        return len(self.hallucination_spans) > 0


# ---------------------------------------------------------------------------
# Experiment configuration records
# ---------------------------------------------------------------------------
class ModelConfig(StrictModel):
    """LLM configuration used in an experiment."""

    provider: str | None = None
    model_name: str | None = None
    temperature: float | None = Field(default=None, ge=0.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    timeout_seconds: float | None = Field(default=None, gt=0)
    input_price_per_1k_tokens: float | None = Field(default=None, ge=0.0)
    output_price_per_1k_tokens: float | None = Field(default=None, ge=0.0)
    currency: str = "USD"


class RetrievalConfig(StrictModel):
    """Retrieval settings (when an experiment uses retrieval)."""

    enabled: bool = False
    retriever_type: str | None = None
    embedding_model: str | None = None
    chunk_size: int | None = Field(default=None, gt=0)
    chunk_overlap: int | None = Field(default=None, ge=0)
    top_k: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _check_overlap(self) -> "RetrievalConfig":
        if (
            self.chunk_size is not None
            and self.chunk_overlap is not None
            and self.chunk_overlap >= self.chunk_size
        ):
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class FaultInjectionMetadata(StrictModel):
    """Describes a deliberately injected fault (designed in notebook 05)."""

    fault_id: str = Field(min_length=1)
    fault_type: str = Field(min_length=1)  # taxonomy not fixed yet
    target_component: str | None = None    # e.g. "retrieval", "prompt", "model", "infrastructure"
    severity: float | None = Field(default=None, ge=0.0, le=1.0)
    parameters: dict[str, Any] = Field(default_factory=dict)
    description: str | None = None


class ExperimentMetadata(StrictModel):
    """Everything needed to identify and reproduce one experiment run."""

    experiment_id: str = Field(min_length=1)
    experiment_name: str
    dataset_name: DatasetName
    description: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    random_seed: int
    sample_size: int | None = Field(default=None, gt=0)
    split: str | None = None
    model: ModelConfig | None = None
    prompt_version: str | None = None
    retrieval: RetrievalConfig | None = None
    fault_injection: FaultInjectionMetadata | None = None
    git_commit: str | None = None
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    notes: str | None = None


# ---------------------------------------------------------------------------
# Observability and evaluation records
# ---------------------------------------------------------------------------
class TokenUsageSource(str, Enum):
    """Where token counts come from. Counts are never invented: when no source
    is available the counts stay None."""

    PROVIDER = "provider"    # reported by the provider's usage metadata
    ESTIMATED = "estimated"  # computed locally (must be labelled as such)


class ObservabilityRecord(StrictModel):
    """Common (operational) observability signals captured for one application call.

    Only identifiers are required; every signal is optional because different
    datasets and experiments expose different signals. Unknown measurements
    stay None; they are never filled with guesses.
    """

    experiment_id: str = Field(min_length=1)
    dataset_name: DatasetName
    sample_id: str = Field(min_length=1)
    provider: str | None = None
    model_name: str | None = None
    prompt_version: str | None = None
    retrieval_configuration: RetrievalConfig | None = None
    timestamp: datetime = Field(default_factory=utc_now)
    # Latency of the final attempt; total_latency_ms includes retries and back-off waits.
    latency_ms: float | None = Field(default=None, ge=0.0)
    total_latency_ms: float | None = Field(default=None, ge=0.0)
    attempts: int | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    token_usage_source: TokenUsageSource | None = None
    estimated_cost: float | None = Field(default=None, ge=0.0)
    pricing_source: str | None = None  # citation of the prices used for estimated_cost
    application_status: ApplicationStatus = ApplicationStatus.SUCCESS
    # True if the provider returned a response (even if the output is unusable);
    # derived from application_status when not given.
    request_success: bool | None = None
    error_type: str | None = None
    error_message: str | None = None
    fault_id: str | None = None  # links to FaultInjectionMetadata when a fault was injected
    extra: dict[str, Any] = Field(default_factory=dict)  # experiment-specific signals

    @model_validator(mode="after")
    def _check_consistency(self) -> "ObservabilityRecord":
        # Derive total tokens when both parts are known.
        if (
            self.total_tokens is None
            and self.input_tokens is not None
            and self.output_tokens is not None
        ):
            # Use object.__setattr__ to avoid re-triggering validate_assignment.
            object.__setattr__(self, "total_tokens", self.input_tokens + self.output_tokens)
        elif (
            self.total_tokens is not None
            and self.input_tokens is not None
            and self.output_tokens is not None
            and self.total_tokens != self.input_tokens + self.output_tokens
        ):
            raise ValueError("total_tokens must equal input_tokens + output_tokens")

        if self.application_status == ApplicationStatus.SUCCESS and self.error_type:
            raise ValueError("error_type must be empty when application_status is 'success'")

        expected_success = {
            ApplicationStatus.SUCCESS: True,
            ApplicationStatus.INVALID_OUTPUT: True,  # a response arrived but is unusable
            ApplicationStatus.ERROR: False,
            ApplicationStatus.TIMEOUT: False,
            ApplicationStatus.SKIPPED: None,
        }[self.application_status]
        if self.request_success is None:
            object.__setattr__(self, "request_success", expected_success)
        elif expected_success is not None and self.request_success != expected_success:
            raise ValueError(
                f"request_success={self.request_success} contradicts "
                f"application_status='{self.application_status.value}'"
            )

        if self.estimated_cost is not None and not self.pricing_source:
            raise ValueError("estimated_cost requires pricing_source (where the prices come from)")
        return self


class QAContextSignals(StrictModel):
    """How the paper context given to the model was built (retrieval/context signals)."""

    paper_id: str
    question_id: str
    context_length: int = Field(ge=0)  # characters of the context block in the prompt
    context_estimated_tokens: int | None = Field(default=None, ge=0)  # local estimate, labelled
    token_estimate_method: str | None = None
    max_context_tokens: int | None = Field(default=None, gt=0)
    number_of_sections: int = Field(ge=0)          # sections (at least partly) included
    total_sections: int = Field(ge=0)              # sections in the paper
    number_of_paragraphs: int = Field(ge=0)        # paragraphs included
    total_paragraphs: int = Field(ge=0)            # paragraphs in the paper
    figure_captions_included: int = Field(default=0, ge=0)
    total_figure_captions: int = Field(default=0, ge=0)
    context_truncated: bool
    truncation_strategy: str
    full_text_available: bool
    prompt_sha256: str | None = None  # hash of the exact prompt sent (reproducibility check)


class QAQualitySignals(StrictModel):
    """Response-level quality-related signals.

    These describe the *form* of the response. They are not correctness labels:
    an answer with evidence can still be wrong, and nothing here has been
    compared with the reference annotations.
    """

    response_format_valid: bool
    answer_present: bool
    answer_length: int = Field(ge=0)        # characters
    answer_length_words: int = Field(ge=0)
    evidence_present: bool
    evidence_count: int = Field(ge=0)
    evidence_length: int = Field(ge=0)      # total characters of all evidence quotes
    # "answerable" | "not_answerable" | "unknown" (format invalid / claim missing)
    answerability_claim: str
    # Share of evidence quotes found verbatim (whitespace-normalised) in the supplied
    # context; None when there is no evidence. A signal, not a hallucination label.
    evidence_in_context_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    format_issues: list[str] = Field(default_factory=list)


class QAExperimentRecord(StrictModel):
    """One question answered by the QA application in one experiment run.

    Reference annotations (from the dataset) and the generated output are kept
    in separate fields. No correctness judgement is stored here.
    """

    experiment_id: str = Field(min_length=1)
    dataset_name: DatasetName = DatasetName.QASPER
    paper_id: str
    question_id: str
    split: str | None = None
    question: str
    reference_annotations: list[QasperAnswer] = Field(default_factory=list)
    generated_answer: str | None = None
    supporting_evidence: list[str] = Field(default_factory=list)
    raw_model_response: str | None = None
    provider: str
    model_name: str
    is_mock: bool
    prompt_version: str
    timestamp: datetime = Field(default_factory=utc_now)
    operational_signals: ObservabilityRecord
    quality_signals: QAQualitySignals | None = None  # None when no response was received
    context_signals: QAContextSignals
    execution_status: ApplicationStatus
    provider_metadata: dict[str, Any] = Field(default_factory=dict)  # e.g. response id, resolved model
    # Fault-injection experiments only (None/default in baseline runs): the
    # controlled case this record belongs to, and whether the answer text is the
    # model's output or a synthetic post-generation modification of it.
    experiment_case_id: str | None = None
    response_origin: ResponseOrigin = ResponseOrigin.MODEL_GENERATED


class EvaluationResult(StrictModel):
    """One task-specific metric value (long format).

    ``sample_id`` is None for aggregate (dataset-level) metrics.
    """

    experiment_id: str = Field(min_length=1)
    dataset_name: DatasetName
    sample_id: str | None = None
    metric_name: str = Field(min_length=1)
    metric_value: float
    evaluator: str | None = None  # e.g. "official_qasper_evaluator", "human", "llm_judge"
    timestamp: datetime = Field(default_factory=utc_now)
    details: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Post-hoc evaluation records (QASPER). Computed AFTER generation, by comparing
# generated answers with the reference annotations. Kept separate from the
# generation-time signals in QAExperimentRecord, which never contain them.
# ---------------------------------------------------------------------------
class QAReferenceScore(StrictModel):
    """Scores of one prediction against ONE reference annotation (per-annotation view)."""

    annotation_id: str | None = None
    answer_type: str  # extractive | abstractive | yes_no | unanswerable
    reference_answer: str  # official reference string (e.g. "Yes", "Unanswerable", joined spans)
    exact_match: bool
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    yes_no_agreement: bool | None = None  # only for yes/no references with a parseable prediction
    reference_evidence_count: int = Field(ge=0)
    evidence_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_coverage: float | None = Field(default=None, ge=0.0, le=1.0)


class QAPredictedEvidenceItem(StrictModel):
    """Where one quoted evidence passage of the model was found in the paper."""

    quote: str  # verbatim from the model
    # paragraph_exact | paragraph_fragment | figure_table | section_heading | not_found_in_paper | empty
    location: str
    mapped_to: str | None = None  # paragraph / "FLOAT SELECTED: <caption>" / heading it maps to


class QAEvidenceEvaluation(StrictModel):
    """Evidence evaluation for one question (see src/evaluation/qasper_evidence_eval.py)."""

    # exact_match | partial_match | no_match | no_predicted_evidence |
    # reference_evidence_unavailable | paper_text_unavailable
    status: str
    predicted_items: list[QAPredictedEvidenceItem] = Field(default_factory=list)
    predicted_evidence_count: int = Field(ge=0)
    predicted_not_in_paper_count: int = Field(ge=0)
    predicted_figure_table_count: int = Field(ge=0)
    reference_evidence_available: bool
    reference_evidence_types: dict[str, int] = Field(default_factory=dict)  # gold item classes
    exact_matches: int = Field(ge=0)    # gold items matched exactly (best reference)
    partial_matches: int = Field(ge=0)  # gold items matched only partially (best reference)
    evidence_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    reliable: bool  # False if gold evidence cannot be matched at paragraph level (see issues)
    reliability_issues: list[str] = Field(default_factory=list)


class QAEvaluationSignals(StrictModel):
    """Headline per-question evaluation signals (post-hoc; not available at generation time)."""

    evaluation_status: str  # evaluated | skipped_no_response | skipped_invalid_response | skipped_no_reference
    answer_type: str | None = None          # question-level: agreed reference type, or "mixed"
    best_reference_type: str | None = None  # type of the best-F1 reference (official by-type convention)
    reference_count: int = Field(ge=0)
    annotator_disagreement: bool | None = None       # references differ in answer type
    unanswerable_disagreement: bool | None = None    # some references unanswerable, others not
    reference_pairwise_f1_mean: float | None = Field(default=None, ge=0.0, le=1.0)  # human-human
    answer_exact_match: bool | None = None  # max over references
    answer_precision: float | None = Field(default=None, ge=0.0, le=1.0)  # of best-F1 reference
    answer_recall: float | None = Field(default=None, ge=0.0, le=1.0)     # of best-F1 reference
    answer_f1: float | None = Field(default=None, ge=0.0, le=1.0)         # max over references
    answer_f1_mean_over_references: float | None = Field(default=None, ge=0.0, le=1.0)
    prediction_claims_unanswerable: bool | None = None
    yes_no_agreement: bool | None = None
    evidence_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_match_status: str | None = None
    evidence_evaluation_reliable: bool | None = None


class QAEvaluationRecord(StrictModel):
    """Evaluation of one generated answer. Links to the QAExperimentRecord by
    (experiment_id, question_id); generated text is copied verbatim for auditability."""

    evaluation_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    dataset_name: DatasetName = DatasetName.QASPER
    question_id: str
    paper_id: str
    split: str | None = None
    provider: str
    model_name: str
    is_mock: bool
    evaluated_at: datetime = Field(default_factory=utc_now)
    evaluator_version: str
    generation_execution_status: ApplicationStatus
    generation_format_valid: bool | None = None
    generated_answer: str | None = None
    supporting_evidence: list[str] = Field(default_factory=list)
    prediction_for_scoring: str | None = None  # exact string scored (after documented mapping)
    prediction_mapping: str | None = None      # e.g. "not_answerable_claim->Unanswerable"
    signals: QAEvaluationSignals
    reference_scores: list[QAReferenceScore] = Field(default_factory=list)
    evidence: QAEvidenceEvaluation | None = None
    notes: list[str] = Field(default_factory=list)
    experiment_case_id: str | None = None  # fault-injection experiments only


# ---------------------------------------------------------------------------
# Controlled failure injection (QASPER; see src/faults/)
# ---------------------------------------------------------------------------
class FailureCategory(str, Enum):
    """Semantic failures change what the application sees or says; operational
    anomalies change how the call behaves. The two are never combined in one case."""

    NONE = "none"
    SEMANTIC = "semantic"
    OPERATIONAL = "operational"


class FailureType(str, Enum):
    """Ground-truth label of a controlled case (assigned by the injection process)."""

    NONE = "none"                              # unmodified case (no *injected* failure)
    RETRIEVAL_FAILURE = "retrieval_failure"    # A: irrelevant context injection
    EVIDENCE_FAILURE = "evidence_failure"      # B: evidence removal
    GENERATION_FAILURE = "generation_failure"  # C: unsupported claim insertion
    SUMMARY_DEGRADATION = "summary_degradation"  # D: interface only (SummEval, later)
    LATENCY_ANOMALY = "latency_anomaly"
    TOKEN_ANOMALY = "token_anomaly"            # defined, not simulated (see src/faults/operational.py)
    EXECUTION_ERROR = "execution_error"


FAILURE_CATEGORY: dict[FailureType, FailureCategory] = {
    FailureType.NONE: FailureCategory.NONE,
    FailureType.RETRIEVAL_FAILURE: FailureCategory.SEMANTIC,
    FailureType.EVIDENCE_FAILURE: FailureCategory.SEMANTIC,
    FailureType.GENERATION_FAILURE: FailureCategory.SEMANTIC,
    FailureType.SUMMARY_DEGRADATION: FailureCategory.SEMANTIC,
    FailureType.LATENCY_ANOMALY: FailureCategory.OPERATIONAL,
    FailureType.TOKEN_ANOMALY: FailureCategory.OPERATIONAL,
    FailureType.EXECUTION_ERROR: FailureCategory.OPERATIONAL,
}


class InjectionStage(str, Enum):
    NONE = "none"
    PRE_GENERATION_CONTEXT = "pre_generation_context"        # A, B: the prompt's paper context
    POST_GENERATION_RESPONSE = "post_generation_response"    # C: a copy of the model's answer
    PROVIDER_CALL = "provider_call"                          # operational: the LLM call itself


class InjectionCase(StrictModel):
    """One controlled experiment case: an unmodified original or one injected variant.

    The label comes from the injection process only, never from the model's
    output. ``failure_type == none`` means "no failure was injected", not
    "the answer is correct": naturally occurring errors are possible in any case.
    Measurements (latency, scores, ...) are NOT stored here; see FaultCaseSignals.
    """

    experiment_case_id: str = Field(min_length=1)
    original_case_id: str = Field(min_length=1)   # the unmodified case of the same question
    fault_run_id: str = Field(min_length=1)
    dataset_name: DatasetName = DatasetName.QASPER
    split: str
    original_question_id: str
    paper_id: str
    question: str
    reference_annotations: list[QasperAnswer] = Field(default_factory=list)  # unchanged
    is_injected: bool
    failure_type: FailureType
    failure_category: FailureCategory
    injection_method: str
    injection_stage: InjectionStage
    ground_truth_failure_label: FailureType
    label_source: str = "controlled_injection"
    original_context: str | None = None   # context string of the unmodified paper
    modified_context: str | None = None   # context string actually sent (A, B); None if unchanged
    original_answer: str | None = None    # answer of the unmodified case (model output)
    modified_answer: str | None = None    # answer under the fault (model output, or synthetic for C)
    modified_answer_origin: ResponseOrigin | None = None
    injected_content: list[str] = Field(default_factory=list)
    injection_metadata: dict[str, Any] = Field(default_factory=dict)
    fault: FaultInjectionMetadata | None = None
    random_seed: int
    injector_version: str
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _check_consistency(self) -> "InjectionCase":
        if self.ground_truth_failure_label != self.failure_type:
            raise ValueError("ground_truth_failure_label must equal failure_type")
        if self.failure_category != FAILURE_CATEGORY[self.failure_type]:
            raise ValueError(f"{self.failure_type.value} is not a {self.failure_category.value} failure")
        if self.is_injected != (self.failure_type != FailureType.NONE):
            raise ValueError("is_injected must be True exactly when a failure type is set")
        if self.label_source != "controlled_injection":
            raise ValueError("labels may only come from the controlled injection process")
        if self.is_injected:
            if self.fault is None or self.fault.fault_id != self.experiment_case_id:
                raise ValueError("injected cases need FaultInjectionMetadata with fault_id == case id")
            if self.experiment_case_id == self.original_case_id:
                raise ValueError("an injected case must point to a different original case")
        else:
            if self.fault is not None or self.modified_context is not None or self.injected_content:
                raise ValueError("an original case cannot carry injected content")
            if self.experiment_case_id != self.original_case_id:
                raise ValueError("an original case is its own original")
        return self


class ExcludedCase(StrictModel):
    """A question for which a scenario could not be applied reliably (never labelled)."""

    fault_run_id: str
    split: str
    original_question_id: str
    paper_id: str
    failure_type: FailureType
    injection_method: str
    reason: str
    details: dict[str, Any] = Field(default_factory=dict)


class CaseOperationalSignals(StrictModel):
    execution_status: ApplicationStatus
    error_type: str | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)
    total_latency_ms: float | None = Field(default=None, ge=0.0)
    attempts: int | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    estimated_cost: float | None = Field(default=None, ge=0.0)
    # "this_case_call", or "original_generation_call" for post-generation faults
    # (no new call is made; the measurements are those of the original call).
    measured_on: str


class CaseQualitySignals(StrictModel):
    evaluation_status: str
    answer_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    answer_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    answer_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    answer_exact_match: bool | None = None
    evidence_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_match_status: str | None = None
    reference_evidence_available: bool | None = None
    evidence_evaluation_reliable: bool | None = None


class CaseContextSignals(StrictModel):
    context_length: int = Field(ge=0)
    context_estimated_tokens: int | None = Field(default=None, ge=0)
    number_of_paragraphs: int = Field(ge=0)
    total_paragraphs: int = Field(ge=0)
    context_truncated: bool
    # Annotation-derived (use reference evidence): for analysis of the controlled
    # setting only, NOT available at inference time, so not detection features.
    gold_evidence_items_identified: int | None = Field(default=None, ge=0)
    gold_evidence_items_in_context: int | None = Field(default=None, ge=0)
    # From the injection metadata.
    removed_evidence_passages: int = Field(default=0, ge=0)
    injected_irrelevant_passages: int = Field(default=0, ge=0)
    injected_irrelevant_passages_in_context: int = Field(default=0, ge=0)


class FaultCaseSignals(StrictModel):
    """Observability view of one case: the label, then the measurements, kept apart."""

    experiment_case_id: str
    original_case_id: str
    fault_run_id: str
    original_question_id: str
    paper_id: str
    split: str
    provider: str
    model_name: str
    is_mock: bool
    failure_type: FailureType
    failure_category: FailureCategory
    is_injected: bool
    response_origin: ResponseOrigin
    operational: CaseOperationalSignals
    quality: CaseQualitySignals
    context: CaseContextSignals


# ---------------------------------------------------------------------------
# RAGTruth (Milestone 7A): dedicated schemas for the preprocessed corpus.
# The older ``RAGTruthRecord``/``HallucinationSpan`` above are kept unchanged
# (placeholder interface used by ``src.data_loader``); the models below are the
# ones produced by ``src.data.ragtruth``. Three things are kept strictly apart:
#   1. original annotation  -> ``original_labels`` (verbatim) + ``spans`` (parsed copy)
#   2. derived labels       -> fields prefixed ``derived_``
#   3. integrity diagnostics -> ``SpanIntegrity`` / ``RAGTruthResponseRecord.integrity_flags``
# None of these may be used as runtime detector features.
# ---------------------------------------------------------------------------
RAGTRUTH_TASK_TYPES = ("QA", "Summary", "Data2txt")
# The four span categories defined in the RAGTruth paper (Niu et al., 2024, Sec. 3.1),
# spelled exactly as in response.jsonl.
RAGTRUTH_LABEL_TYPES = (
    "Evident Conflict", "Subtle Conflict", "Evident Baseless Info", "Subtle Baseless Info",
)


class _RAGTruthSourceBase(StrictModel):
    source_id: str
    task_type: str
    source: str                      # originating corpus as named by RAGTruth (MARCO, Yelp, CNN/DM, Recent News)
    prompt: str                      # exact generation prompt (verbatim)
    source_info: Any                 # verbatim original value (str or JSON object, key order kept)
    split: str | None = None         # official split, taken from the source's responses
    raw_line_number: int = Field(ge=1)


class RAGTruthQASource(_RAGTruthSourceBase):
    """QA task (MS MARCO): a question and the retrieved passages (one string)."""

    task_type: str = "QA"
    question: str
    passages: str                    # verbatim; RAGTruth stores the 3 passages in one string


class RAGTruthSummarySource(_RAGTruthSourceBase):
    """Summarization task (CNN/DM or Recent News): the article to summarise."""

    task_type: str = "Summary"
    article: str


class RAGTruthData2TextSource(_RAGTruthSourceBase):
    """Data-to-text task (Yelp): structured business data (JSON object)."""

    task_type: str = "Data2txt"
    structured_data: dict[str, Any]


class SpanIntegrity(StrictModel):
    """Checks of one annotated span against the response text (never repaired)."""

    offsets_are_int: bool
    in_range: bool                   # 0 <= start <= end <= len(response) (code points)
    non_empty: bool
    text_matches: bool               # response[start:end] == text (zero-based, end-exclusive)
    occurrences_of_text: int | None  # how often ``text`` appears in the response (ambiguity)
    known_label_type: bool
    overlaps_other_span: bool
    exact_duplicate_of_other_span: bool  # same start/end/label_type as another span of the response


class RAGTruthSpan(StrictModel):
    """Parsed copy of one original label entry, plus integrity checks."""

    span_index: int = Field(ge=0)    # position in the original ``labels`` list
    start: Any = None                # kept as given (not coerced) so invalid values stay visible
    end: Any = None
    text: Any = None
    label_type: Any = None
    meta: Any = None                 # annotator comment (verbatim)
    due_to_null: Any = None
    implicit_true: Any = None
    integrity: SpanIntegrity


class RAGTruthResponseRecord(StrictModel):
    """One generated response with its original annotation and separately derived labels."""

    response_id: str
    source_id: str
    task_type: str
    source: str
    model: str                       # generator model id as given by RAGTruth
    temperature: Any = None
    split: str                       # official split (train | test)
    quality: str                     # official response-quality field (good | incorrect_refusal | truncated)
    response: str                    # verbatim
    original_labels: list[Any]       # verbatim ``labels`` list
    spans: list[RAGTruthSpan]
    raw_line_number: int = Field(ge=1)
    # --- derived (documented rule, see src/data/ragtruth/labels.py) -----------------
    derived_label_rule_version: str
    derived_hallucination: bool | None
    derived_label_status: str
    derived_hallucination_excluding_implicit_true: bool | None
    derived_n_spans: int = Field(ge=0)
    derived_n_distinct_spans: int = Field(ge=0)
    derived_span_counts_by_label_type: dict[str, int]
    derived_official_baseline_eligible: bool   # quality == "good" (filter used by the official baseline code)
    integrity_flags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_derivation(self) -> "RAGTruthResponseRecord":
        if self.derived_hallucination is True and not self.original_labels:
            raise ValueError("positive derived label requires at least one original label")
        if self.derived_hallucination is False and self.original_labels:
            raise ValueError("negative derived label requires an empty original label list")
        return self


class RAGTruthExclusion(StrictModel):
    """A raw line that could not be converted, and why (nothing is dropped silently)."""

    file: str
    raw_line_number: int = Field(ge=1)
    record_key: str | None = None
    reason: str
    detail: str | None = None
