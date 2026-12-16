"""Single entry point: ``extract_signals(RuntimeInput) -> {feature: value}``.

Returns every feature column (common + all task-specific). Task-specific columns
of other tasks are ``None`` (not applicable), never zero.
"""

from __future__ import annotations

from typing import Any

from src.observability.ragtruth.common import common_signals
from src.observability.ragtruth.data2txt import D2T_KEYS, data2txt_signals
from src.observability.ragtruth.inputs import RuntimeInput
from src.observability.ragtruth.qa import QA_KEYS, qa_signals
from src.observability.ragtruth.summary import SUMMARY_KEYS, summary_signals

SIGNALS_VERSION = "ragtruth-runtime-quality-v1"
PREFIX = "rq_"


def extract_signals(inp: RuntimeInput) -> dict[str, Any]:
    if not isinstance(inp, RuntimeInput):
        raise TypeError("extract_signals only accepts a RuntimeInput")
    sig = common_signals(inp.response, inp.context_text)
    task: dict[str, Any] = dict.fromkeys(QA_KEYS + SUMMARY_KEYS + D2T_KEYS)
    if inp.task_type == "QA":
        task.update(qa_signals(inp.question, inp.context_text, inp.prompt, inp.response))
    elif inp.task_type == "Summary":
        task.update(summary_signals(inp.context_text, inp.prompt, inp.response))
    elif inp.task_type == "Data2txt":
        task.update(data2txt_signals(inp.structured_data, inp.response))
    else:
        raise ValueError(f"unknown task_type {inp.task_type!r}")
    sig.update(task)
    return {PREFIX + k: v for k, v in sig.items()}
