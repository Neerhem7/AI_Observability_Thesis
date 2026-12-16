"""Tests for the baseline QASPER QA application.

No API key, network access or real LLM call is needed: providers are the
mock (optionally scripted) or fake SDK clients.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.experiments.qa_signals import Pricing, operational_signals, quality_signals
from src.experiments.qasper_context import ContextSettings, build_paper_context
from src.experiments.qasper_prompt import (
    PROMPT_VERSION,
    SYSTEM_INSTRUCTION,
    build_user_prompt,
    parse_response,
    prompt_sha256,
)
from src.experiments.run_qa import (
    FAILED_ARCHIVE_FILE,
    METADATA_FILE,
    PARTIAL_LINE_FILE,
    RECORDS_FILE,
    SUMMARY_FILE,
    RunAborted,
    RunSettings,
    experiments_root,
    load_records_safely,
    run_experiment,
    settings_from_config,
)
from src.llm import LLMRequest, LLMResponse, ProviderError, ProviderErrorKind, TokenUsage, create_provider
from src.llm.mock_provider import MOCK_MODEL_NAME, MockProvider
from src.llm.retry import CallOutcome, RetryPolicy, call_with_retries
from src.schemas import (
    ApplicationStatus,
    ObservabilityRecord,
    QAExperimentRecord,
    QasperAnswer,
    QasperFigure,
    QasperPaper,
    QasperRecord,
    QasperSection,
    TokenUsageSource,
)

GOOD_JSON = json.dumps({"answer": "BiLSTM", "evidence": ["We use a BiLSTM encoder."], "answerable": True})
NOT_AVAILABLE_JSON = json.dumps(
    {"answer": "The information is not available in the paper.", "evidence": [], "answerable": False}
)
NO_SLEEP = lambda _s: None  # noqa: E731


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------
def make_paper(pid="p1", n_sections=3, paras_per_section=2, para_len=200):
    sections = [
        QasperSection(
            section_name=f"Section {s}",
            paragraphs=[f"S{s}P{p} " + "x" * para_len for p in range(paras_per_section)],
        )
        for s in range(n_sections)
    ]
    sections[0] = QasperSection(section_name="Intro", paragraphs=["We use a BiLSTM encoder."] + sections[0].paragraphs[1:])
    return QasperPaper(
        paper_id=pid, split="validation", title=f"Title {pid}", abstract="An abstract.",
        full_text=sections, figures_and_tables=[QasperFigure(caption="Table 1: Results.", file="t1.png")],
    )


def make_answers():
    return [
        QasperAnswer(annotation_id="a1", worker_id="w1", answer_type="extractive", answer_text="BiLSTM",
                     extractive_spans=["BiLSTM"], evidence=["We use a BiLSTM encoder."],
                     highlighted_evidence=["BiLSTM"]),
        QasperAnswer(annotation_id="a2", worker_id="w2", answer_type="unanswerable",
                     answer_text="Unanswerable", unanswerable=True),
    ]


def make_question(qid, pid="p1"):
    return QasperRecord(
        sample_id=qid, split="validation", paper_id=pid, title=f"Title {pid}", abstract="An abstract.",
        question_id=qid, question=f"What encoder ({qid})?", answers=make_answers(),
        metadata={"data_quality_issues": []},
    )


@pytest.fixture
def qa_config(tmp_config):
    """tmp_config with synthetic processed pilot files for the validation split."""
    from src.config import get_dataset_config

    out = get_dataset_config(tmp_config, "qasper")["processed_dir"] / "pilot"
    out.mkdir(parents=True)
    papers = [make_paper("p1"), make_paper("p2")]
    questions = [make_question(f"q{i}", "p1" if i < 3 else "p2") for i in range(6)]
    (out / "qasper_validation_papers.jsonl").write_text(
        "".join(json.dumps(p.model_dump(mode="json")) + "\n" for p in papers))
    (out / "qasper_validation_questions.jsonl").write_text(
        "".join(json.dumps(q.model_dump(mode="json", exclude={"full_text", "figures_and_tables"})) + "\n"
                for q in questions))
    tmp_config["model"]["pricing"] = {"currency": "USD", "applies_to_model": None,
                                      "input_per_1k_tokens": None, "output_per_1k_tokens": None, "source": None}
    return tmp_config


def settings(**kw):
    base = dict(dataset="qasper", split="validation", pilot=True, provider="mock",
                model=MOCK_MODEL_NAME, seed=42)
    base.update(kw)
    return RunSettings(**base)


class FakePaidProvider(MockProvider):
    """Scripted provider that pretends to be a real (non-mock) provider."""

    name = "fake"
    is_mock = False

    def __init__(self, script=None, usage=None):
        super().__init__("fake-model", script=script)
        self._usage = usage

    def _response(self, text):
        return LLMResponse(text=text, usage=self._usage or TokenUsage.unknown(), model=self.model)


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
def test_prompt_contains_required_instruction_context_question_and_format():
    assert SYSTEM_INSTRUCTION.startswith("You are answering a question about a scientific research paper.")
    assert "Do not invent facts or supporting evidence." in SYSTEM_INSTRUCTION
    prompt = build_user_prompt("Title: T\nAbstract:\nA", "Which encoder?")
    assert "Title: T" in prompt and "Question: Which encoder?" in prompt
    for key in ('"answer"', '"evidence"', '"answerable"', "not available"):
        assert key in prompt
    assert prompt_sha256(SYSTEM_INSTRUCTION, prompt) == prompt_sha256(SYSTEM_INSTRUCTION, prompt)
    assert prompt_sha256(SYSTEM_INSTRUCTION, prompt) != prompt_sha256(SYSTEM_INSTRUCTION, prompt + " ")


@pytest.mark.parametrize("text, valid, answerable, issue", [
    (GOOD_JSON, True, True, None),
    (NOT_AVAILABLE_JSON, True, False, None),
    ("```json\n" + GOOD_JSON + "\n```", True, True, "json_in_code_fence"),
    ("Sure! " + GOOD_JSON, True, True, "json_with_surrounding_text"),
    ("The answer is BiLSTM.", False, None, "not_json"),
    ("", False, None, "empty_response"),
    (json.dumps({"answer": "x", "evidence": "one quote", "answerable": True}), False, True, "evidence_not_a_list"),
    (json.dumps({"answer": "x", "evidence": []}), False, None, "answerable_missing_or_not_bool"),
    (json.dumps({"answer": "n/a", "evidence": ["q"], "answerable": False}), True, False, "not_answerable_but_evidence_given"),
])
def test_parse_response(text, valid, answerable, issue):
    parsed = parse_response(text)
    assert parsed.format_valid is valid and parsed.answerable is answerable
    if issue:
        assert issue in parsed.issues


def test_unparseable_response_gets_no_invented_answer():
    parsed = parse_response("I think it is BiLSTM")
    assert parsed.answer is None and parsed.evidence == [] and parsed.answerable is None


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------
def test_context_order_and_content_without_limit():
    paper = make_paper()
    ctx = build_paper_context(paper.title, paper.abstract, paper.full_text, paper.figures_and_tables,
                              ContextSettings(max_context_tokens=None))
    t = ctx.text
    assert t.index("Title: Title p1") < t.index("Abstract:") < t.index("Section: Intro") \
        < t.index("Section: Section 1") < t.index("Section: Section 2") < t.index("Table 1: Results.")
    assert not ctx.truncated and ctx.paragraphs_included == ctx.total_paragraphs == 6
    assert ctx.sections_included == 3 and ctx.captions_included == 1
    assert ctx.estimated_tokens == round(len(t) / 4)


def test_context_truncation_is_recorded_and_keeps_title_abstract():
    paper = make_paper(n_sections=5, paras_per_section=4, para_len=400)
    ctx = build_paper_context(paper.title, paper.abstract, paper.full_text, paper.figures_and_tables,
                              ContextSettings(max_context_tokens=300))  # ~1200 chars
    assert ctx.truncated
    assert 0 < ctx.paragraphs_included < ctx.total_paragraphs
    assert ctx.captions_included == 0
    assert ctx.text.startswith("Title: Title p1\nAbstract:\nAn abstract.")
    assert f"{ctx.total_paragraphs - ctx.paragraphs_included} of {ctx.total_paragraphs} paragraphs" in ctx.text
    # Whole paragraphs only: every included paragraph appears complete.
    included = [p for s in paper.full_text for p in s.paragraphs][: ctx.paragraphs_included]
    assert all(p in ctx.text for p in included)
    # Original data untouched.
    assert sum(len(s.paragraphs) for s in paper.full_text) == 20


def test_title_and_abstract_kept_even_if_over_budget():
    ctx = build_paper_context("T", "A" * 5000, [QasperSection(section_name="S", paragraphs=["p"])], [],
                              ContextSettings(max_context_tokens=10))
    assert "A" * 5000 in ctx.text and ctx.truncated and ctx.paragraphs_included == 0


def test_missing_full_text_is_stated_not_hidden():
    ctx = build_paper_context("T", None, None, None, ContextSettings())
    assert "(not available)" in ctx.text and "full text of this paper is not available" in ctx.text
    assert ctx.full_text_available is False and ctx.total_paragraphs == 0


def test_invalid_context_settings():
    with pytest.raises(ValueError):
        ContextSettings(max_context_tokens=0)


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------
def test_mock_provider_is_deterministic_labelled_and_reports_no_usage():
    req = LLMRequest(system_prompt="s", user_prompt="u1", model=MOCK_MODEL_NAME)
    a, b = MockProvider().generate(req), MockProvider().generate(req)
    assert a == b and a.usage == TokenUsage.unknown()
    assert "[MOCK]" in a.text
    outputs = {MockProvider().generate(LLMRequest("s", f"u{i}", MOCK_MODEL_NAME)).text for i in range(60)}
    assert any(parse_response(o).answerable is False for o in outputs)       # "not available" mode
    assert any(not parse_response(o).format_valid for o in outputs)          # malformed mode


def test_no_silent_mock_fallback(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderError) as e:
        create_provider("openai", "some-model")
    assert e.value.kind is ProviderErrorKind.CONFIGURATION and e.value.fatal
    with pytest.raises(ProviderError, match="No model configured"):
        create_provider("openai", None)
    with pytest.raises(ProviderError, match="Unknown provider"):
        create_provider("nope", "m")


def test_mock_never_takes_real_model_name(qa_config):
    qa_config["model"]["model_name"] = "real-model-x"
    s = settings_from_config(qa_config, provider="mock")
    assert s.model == MOCK_MODEL_NAME
    with pytest.raises(ValueError):
        settings_from_config(qa_config, provider="openai", model="mock-qa-v1")


def _fake_openai_client(response=None, error=None):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if error is not None:
            raise error
        return response

    return SimpleNamespace(responses=SimpleNamespace(create=create)), calls


def test_openai_provider_maps_usage_and_request():
    from src.llm.openai_provider import OpenAIProvider

    resp = SimpleNamespace(
        output_text=GOOD_JSON, id="resp_1", model="model-2026-01-01", status="completed",
        incomplete_details=None, usage=SimpleNamespace(input_tokens=1200, output_tokens=40, total_tokens=1240),
    )
    client, calls = _fake_openai_client(resp)
    provider = OpenAIProvider("model", client=client)
    out = provider.generate(LLMRequest("sys", "user", "model", temperature=0.0, top_p=None,
                                       max_output_tokens=256, timeout_seconds=30))
    assert out.usage == TokenUsage(1200, 40, 1240, TokenUsageSource.PROVIDER)
    assert out.resolved_model == "model-2026-01-01" and out.response_id == "resp_1"
    sent = calls[0]
    assert sent["instructions"] == "sys" and sent["input"] == "user" and sent["store"] is False
    assert sent["temperature"] == 0.0 and "top_p" not in sent and sent["max_output_tokens"] == 256


def test_openai_provider_missing_usage_stays_null():
    from src.llm.openai_provider import OpenAIProvider

    resp = SimpleNamespace(output_text="x", id="r", model="m", status="completed",
                           incomplete_details=None, usage=None)
    out = OpenAIProvider("m", client=_fake_openai_client(resp)[0]).generate(LLMRequest("s", "u", "m"))
    assert out.usage == TokenUsage.unknown()


def test_openai_error_mapping():
    openai = pytest.importorskip("openai")
    from src.llm.openai_provider import OpenAIProvider, map_openai_error

    # The SDK's HTTP library differs by version (httpx2 in openai>=3, httpx before).
    try:
        import httpx2 as httpx
    except ImportError:
        httpx = pytest.importorskip("httpx")
    req = httpx.Request("POST", "https://api.example/v1/responses")

    def status_error(cls, code, body=None, headers=None):
        return cls("boom", response=httpx.Response(code, request=req, headers=headers or {}), body=body)

    rl = map_openai_error(status_error(openai.RateLimitError, 429, headers={"retry-after": "7"}))
    assert rl.kind is ProviderErrorKind.RATE_LIMIT and rl.retryable and rl.retry_after_seconds == 7.0
    quota = map_openai_error(status_error(openai.RateLimitError, 429, body={"error": {"code": "insufficient_quota"}}))
    assert quota.kind is ProviderErrorKind.QUOTA and quota.fatal
    assert map_openai_error(status_error(openai.AuthenticationError, 401)).fatal
    assert map_openai_error(status_error(openai.NotFoundError, 404)).kind is ProviderErrorKind.NOT_FOUND
    ctx = map_openai_error(status_error(openai.BadRequestError, 400, body={"error": {"code": "context_length_exceeded"}}))
    assert ctx.kind is ProviderErrorKind.CONTEXT_LENGTH and not ctx.retryable and not ctx.fatal
    assert map_openai_error(status_error(openai.InternalServerError, 503)).retryable
    assert map_openai_error(openai.APITimeoutError(request=req)).kind is ProviderErrorKind.TIMEOUT
    assert map_openai_error(openai.APIConnectionError(request=req)).kind is ProviderErrorKind.CONNECTION

    # 7G policy: a 429 without any billing / rate-limit evidence is unclassified and fatal (not retried) ...
    client, _ = _fake_openai_client(error=status_error(openai.RateLimitError, 429))
    with pytest.raises(ProviderError) as e:
        OpenAIProvider("m", client=client).generate(LLMRequest("s", "u", "m"))
    assert e.value.kind is ProviderErrorKind.UNCLASSIFIED_429 and e.value.fatal and not e.value.retryable
    # ... while a 429 with rate-limit evidence still surfaces as a retryable rate limit
    client, _ = _fake_openai_client(error=status_error(openai.RateLimitError, 429,
                                                       body={"code": "rate_limit_exceeded", "type": "requests"}))
    with pytest.raises(ProviderError) as e:
        OpenAIProvider("m", client=client).generate(LLMRequest("s", "u", "m"))
    assert e.value.kind is ProviderErrorKind.RATE_LIMIT and e.value.retryable


# ---------------------------------------------------------------------------
# Retries
# ---------------------------------------------------------------------------
def test_retry_on_rate_limit_then_success_honours_retry_after():
    waits = []
    provider = MockProvider(script=[
        ProviderError(ProviderErrorKind.RATE_LIMIT, "slow down", retry_after_seconds=5.0), GOOD_JSON])
    out = call_with_retries(provider, LLMRequest("s", "u", "m"),
                            RetryPolicy(max_retries=3, initial_backoff_seconds=1, jitter_fraction=0), sleep=waits.append)
    assert out.error is None and out.attempts == 2 and waits == [5.0]
    assert out.attempt_errors == ["rate_limit"] and out.total_latency_ms >= out.latency_ms


def test_retries_exhausted_and_non_retryable_not_retried():
    timeouts = [ProviderError(ProviderErrorKind.TIMEOUT, "t")] * 3
    out = call_with_retries(MockProvider(script=timeouts), LLMRequest("s", "u", "m"),
                            RetryPolicy(max_retries=2), sleep=NO_SLEEP)
    assert out.response is None and out.attempts == 3 and out.error.kind is ProviderErrorKind.TIMEOUT
    out = call_with_retries(MockProvider(script=[ProviderError(ProviderErrorKind.BAD_REQUEST, "bad"), GOOD_JSON]),
                            LLMRequest("s", "u", "m"), RetryPolicy(max_retries=3), sleep=NO_SLEEP)
    assert out.attempts == 1 and out.error.kind is ProviderErrorKind.BAD_REQUEST


def test_unexpected_provider_exception_is_recorded_not_raised():
    class Broken(MockProvider):
        def generate(self, request):
            raise KeyError("bug")

    out = call_with_retries(Broken(), LLMRequest("s", "u", "m"), RetryPolicy(), sleep=NO_SLEEP)
    assert out.error.kind is ProviderErrorKind.UNKNOWN and "KeyError" in out.error.message


# ---------------------------------------------------------------------------
# Signals and cost
# ---------------------------------------------------------------------------
def _outcome(text=GOOD_JSON, usage=None, error=None):
    resp = None if error else LLMResponse(text=text, usage=usage or TokenUsage.unknown(), model="m")
    return CallOutcome(response=resp, error=error, attempts=1, latency_ms=12.5, total_latency_ms=12.5)


def _ops(outcome, status, pricing=Pricing()):
    return operational_signals(experiment_id="e", question_id="q", provider="p", model_name="m",
                               prompt_version=PROMPT_VERSION, outcome=outcome, status=status, pricing=pricing)


def test_operational_signals_success_and_missing_usage():
    rec = _ops(_outcome(), ApplicationStatus.SUCCESS)
    assert rec.request_success is True and rec.latency_ms == 12.5 and rec.error_type is None
    assert rec.input_tokens is None and rec.total_tokens is None and rec.token_usage_source is None
    assert rec.estimated_cost is None and rec.pricing_source is None


def test_operational_signals_error():
    err = ProviderError(ProviderErrorKind.SERVER, "503 upstream", status_code=503)
    rec = _ops(_outcome(error=err), ApplicationStatus.ERROR)
    assert rec.request_success is False and rec.error_type == "server_error"
    assert rec.error_message == "503 upstream" and rec.extra["http_status"] == 503


def test_cost_only_with_matching_model_and_source():
    usage = TokenUsage(2000, 500, 2500, TokenUsageSource.PROVIDER)
    good = Pricing(model="m", input_per_1k_tokens=0.5, output_per_1k_tokens=2.0, source="https://example/pricing")
    rec = _ops(_outcome(usage=usage), ApplicationStatus.SUCCESS, good)
    assert rec.estimated_cost == pytest.approx(2.0) and "https://example/pricing" in rec.pricing_source
    assert rec.token_usage_source is TokenUsageSource.PROVIDER
    other_model = Pricing(model="other", input_per_1k_tokens=0.5, output_per_1k_tokens=2.0, source="s")
    assert _ops(_outcome(usage=usage), ApplicationStatus.SUCCESS, other_model).estimated_cost is None
    no_source = Pricing(model="m", input_per_1k_tokens=0.5, output_per_1k_tokens=2.0, source=None)
    assert _ops(_outcome(usage=usage), ApplicationStatus.SUCCESS, no_source).estimated_cost is None
    assert _ops(_outcome(), ApplicationStatus.SUCCESS, good).estimated_cost is None  # no usage -> no cost


def test_schema_guards_cost_source_and_success_consistency():
    with pytest.raises(ValueError, match="pricing_source"):
        ObservabilityRecord(experiment_id="e", dataset_name="qasper", sample_id="s", estimated_cost=0.1)
    with pytest.raises(ValueError, match="contradicts"):
        ObservabilityRecord(experiment_id="e", dataset_name="qasper", sample_id="s",
                            application_status="error", error_type="x", request_success=True)
    assert ObservabilityRecord(experiment_id="e", dataset_name="qasper", sample_id="s",
                               application_status="invalid_output", error_type="x").request_success is True


def test_quality_signals():
    q = quality_signals(parse_response(GOOD_JSON), "Intro\nWe use a  BiLSTM\nencoder. More text.")
    assert q.response_format_valid and q.answer_present and q.answer_length == 6
    assert q.evidence_present and q.evidence_count == 1 and q.answerability_claim == "answerable"
    assert q.evidence_in_context_ratio == 1.0  # whitespace-normalised verbatim match
    q2 = quality_signals(parse_response(json.dumps(
        {"answer": "a", "evidence": ["invented quote"], "answerable": True})), "context")
    assert q2.evidence_in_context_ratio == 0.0
    q3 = quality_signals(parse_response("not json"), "context")
    assert not q3.response_format_valid and not q3.answer_present and q3.answerability_claim == "unknown"
    assert q3.evidence_in_context_ratio is None


# ---------------------------------------------------------------------------
# End-to-end runs (JSONL output, annotations, resume)
# ---------------------------------------------------------------------------
def test_mock_run_writes_one_valid_record_per_question(qa_config):
    run_dir, summary = run_experiment(qa_config, settings(num_questions=4), sleep=NO_SLEEP)
    assert run_dir.parent.name == "mock"  # kept apart from real-model results
    lines = (run_dir / RECORDS_FILE).read_text().splitlines()
    records = [QAExperimentRecord.model_validate_json(l) for l in lines]
    assert len(records) == 4 and len({r.question_id for r in records}) == 4
    meta = json.loads((run_dir / METADATA_FILE).read_text())
    assert meta["config_snapshot"]["is_mock"] is True and meta["prompt_version"] == PROMPT_VERSION
    assert meta["config_snapshot"]["selected_question_ids"] == [r.question_id for r in records]
    for r in records:
        assert r.is_mock and r.provider == "mock" and r.experiment_id == meta["experiment_id"]
        assert r.operational_signals.input_tokens is None  # mock has no usage
        assert r.context_signals.paper_id == r.paper_id and r.context_signals.prompt_sha256
        assert "correct" not in json.dumps(r.model_dump(mode="json")).lower()
    saved = json.loads((run_dir / SUMMARY_FILE).read_text())
    assert saved["records_written"] == 4 and saved["operational"]["records_with_token_usage"] == 0
    assert "NOT been evaluated" in saved["note"]


def test_reference_annotations_preserved_and_separate(qa_config):
    run_dir, _ = run_experiment(qa_config, settings(question_ids=("q0",)), provider=MockProvider(script=[GOOD_JSON]),
                                sleep=NO_SLEEP)
    rec = QAExperimentRecord.model_validate_json((run_dir / RECORDS_FILE).read_text().splitlines()[0])
    assert rec.reference_annotations == make_answers()
    assert rec.generated_answer == "BiLSTM" and rec.supporting_evidence == ["We use a BiLSTM encoder."]
    assert rec.raw_model_response == GOOD_JSON
    assert rec.quality_signals.evidence_in_context_ratio == 1.0


def test_seeded_selection_is_reproducible(qa_config):
    a, _ = run_experiment(qa_config, settings(num_questions=3), sleep=NO_SLEEP)
    b, _ = run_experiment(qa_config, settings(num_questions=3), sleep=NO_SLEEP)
    ids = lambda d: json.loads((d / METADATA_FILE).read_text())["config_snapshot"]["selected_question_ids"]  # noqa: E731
    assert a != b and ids(a) == ids(b)  # new folder per run, same questions


class InterruptAfter(MockProvider):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def generate(self, request):
        if len(self.calls) >= self.n:
            raise KeyboardInterrupt
        return super().generate(request)


def test_interrupted_run_can_be_resumed_without_duplicates(qa_config):
    with pytest.raises(KeyboardInterrupt):
        run_experiment(qa_config, settings(), provider=InterruptAfter(2), sleep=NO_SLEEP)
    run_dir = next((experiments_root(qa_config) / "mock").iterdir())
    assert len(load_records_safely(run_dir)) == 2  # saved incrementally
    assert json.loads((run_dir / SUMMARY_FILE).read_text())["questions_remaining"] == 4

    provider = MockProvider()
    _, summary = run_experiment(qa_config, resume_run_id=run_dir.name, provider=provider, sleep=NO_SLEEP)
    assert len(provider.calls) == 4  # only the missing questions
    rows = load_records_safely(run_dir)
    assert len(rows) == 6 and len({r["question_id"] for r in rows}) == 6
    assert summary["questions_remaining"] == 0

    provider2 = MockProvider()
    run_experiment(qa_config, resume_run_id=run_dir.name, provider=provider2, sleep=NO_SLEEP)
    assert provider2.calls == []  # nothing left to do


def test_resume_repairs_partial_last_line(qa_config):
    run_dir, _ = run_experiment(qa_config, settings(num_questions=3), sleep=NO_SLEEP)
    path = run_dir / RECORDS_FILE
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:2]) + "\n" + lines[2][:50])  # simulate a crash mid-write
    run_experiment(qa_config, resume_run_id=run_dir.name, sleep=NO_SLEEP)
    rows = load_records_safely(run_dir)
    assert len(rows) == 3 and (run_dir / PARTIAL_LINE_FILE).exists()


def test_resume_refuses_different_provider(qa_config):
    run_dir, _ = run_experiment(qa_config, settings(num_questions=2), sleep=NO_SLEEP)
    with pytest.raises(ValueError, match="Cannot resume"):
        run_experiment(qa_config, resume_run_id=run_dir.name, provider=FakePaidProvider(), sleep=NO_SLEEP)


def test_failed_requests_recorded_then_retried_with_archive(qa_config):
    err = ProviderError(ProviderErrorKind.BAD_REQUEST, "bad request", status_code=400)
    provider = MockProvider(script=[GOOD_JSON, err, GOOD_JSON])
    run_dir, summary = run_experiment(qa_config, settings(num_questions=3), provider=provider, sleep=NO_SLEEP)
    rows = load_records_safely(run_dir)
    failed = [r for r in rows if r["execution_status"] == "error"]
    assert len(failed) == 1 and failed[0]["generated_answer"] is None and failed[0]["quality_signals"] is None
    assert failed[0]["operational_signals"]["error_type"] == "bad_request"
    assert summary["execution_status"] == {"error": 1, "success": 2}

    run_experiment(qa_config, resume_run_id=run_dir.name, provider=MockProvider(script=[GOOD_JSON]),
                   retry_failed=True, sleep=NO_SLEEP)
    rows = load_records_safely(run_dir)
    assert len(rows) == 3 and all(r["execution_status"] == "success" for r in rows)
    archived = (run_dir / FAILED_ARCHIVE_FILE).read_text().splitlines()
    assert len(archived) == 1 and json.loads(archived[0])["question_id"] == failed[0]["question_id"]


def test_fatal_error_aborts_without_writing_record(qa_config):
    provider = MockProvider(script=[GOOD_JSON, ProviderError(ProviderErrorKind.AUTHENTICATION, "bad key")])
    with pytest.raises(RunAborted, match="authentication"):
        run_experiment(qa_config, settings(num_questions=3), provider=provider, sleep=NO_SLEEP)
    run_dir = next((experiments_root(qa_config) / "mock").iterdir())
    assert len(load_records_safely(run_dir)) == 1


def test_consecutive_failures_abort(qa_config):
    errs = [ProviderError(ProviderErrorKind.BAD_REQUEST, "bad")] * 6
    with pytest.raises(RunAborted, match="consecutive"):
        run_experiment(qa_config, settings(abort_after_consecutive_failures=2), provider=MockProvider(script=errs),
                       sleep=NO_SLEEP)


def test_paid_run_needs_confirmation_and_creates_nothing(qa_config):
    with pytest.raises(RunAborted, match="--yes"):
        run_experiment(qa_config, settings(provider="fake", model="fake-model", confirm_paid_run_above=2),
                       provider=FakePaidProvider(), sleep=NO_SLEEP)
    assert not experiments_root(qa_config).exists()
    usage = TokenUsage(100, 10, 110, TokenUsageSource.PROVIDER)
    run_dir, summary = run_experiment(
        qa_config, settings(provider="fake", model="fake-model", confirm_paid_run_above=2, num_questions=3),
        provider=FakePaidProvider(script=[GOOD_JSON] * 3, usage=usage), confirmed=True, sleep=NO_SLEEP)
    assert run_dir.parent.name == "baseline"
    assert summary["operational"]["input_tokens_total_known"] == 300
    assert summary["operational"]["records_with_cost"] == 0  # no pricing configured -> no cost
