"""Write the machine-readable 7D design artefacts (schemas, template, allowlists).

Generated from the code so the documents cannot drift from the implementation.
Reads the processed RAGTruth sources only to count available official-train
context groups per stratum; selects nothing and calls nothing.

    python -m src.experiments.hybrid.design_docs [--config configs/experiment_config.yaml]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from .annotation_schema import ANNOTATION_SCHEMA_VERSION, AdjudicatedLabel, Annotation
from .experiment_spec import APPROVAL_PHRASE, PROMPT_VERSION, SYSTEM_PROMPT, TASK_INPUT_SPECS, _context_hash, load_sources
from .features import (EXCLUDED_TELEMETRY_FIELDS, FAMILIES, HYBRID_FORBIDDEN, OPERATIONAL_FEATURES, family_allowlist)
from .instrumentation import UNAVAILABLE_PROCESSING, UNAVAILABLE_TTFT
from .telemetry import FIELD_PROVENANCE, TELEMETRY_SCHEMA_VERSION, OperationalTelemetry

GENERATED = ["telemetry_schema.json", "annotation_schema.json", "pilot_config_template.yaml",
             "task_input_specs.json", "feature_family_allowlists.json", "source_availability.json"]


def _dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str, ensure_ascii=False) + "\n", encoding="utf-8")


def write(config: dict[str, Any], out: Path | None = None) -> list[Path]:
    hx = config["hybrid_experiment"]
    out = Path(out or hx["design_dir"])
    out.mkdir(parents=True, exist_ok=True)
    _dump(out / "telemetry_schema.json", {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "allowed_provenance_per_field": {k: sorted(p.value for p in v) for k, v in FIELD_PROVENANCE.items()},
        "always_unavailable_with_current_provider_layer": {"time_to_first_token_ms": UNAVAILABLE_TTFT,
                                                           "provider_processing_ms": UNAVAILABLE_PROCESSING},
        "json_schema": OperationalTelemetry.model_json_schema()})
    _dump(out / "annotation_schema.json", {
        "schema_version": ANNOTATION_SCHEMA_VERSION,
        "annotation": Annotation.model_json_schema(), "adjudicated_label": AdjudicatedLabel.model_json_schema()})
    pilot = hx["pilot"]
    (out / "pilot_config_template.yaml").write_text(
        "# Template for the FUTURE real pilot (copied from configs/experiment_config.yaml: hybrid_experiment.pilot).\n"
        "# All real-run fields are unset. Filling them in does not start anything: a separate, user-approved\n"
        "# execution step is required. Required acknowledgement phrase (filled with the gate values):\n"
        f"#   {APPROVAL_PHRASE!r}\n"
        + yaml.safe_dump({"pilot": pilot}, sort_keys=False), encoding="utf-8")
    _dump(out / "task_input_specs.json", {"prompt_version": PROMPT_VERSION, "system_prompt": SYSTEM_PROMPT,
                                          "tasks": TASK_INPUT_SPECS})
    _dump(out / "feature_family_allowlists.json", {
        "families": {t: {f: family_allowlist(f, t) for f in FAMILIES} for t in TASK_INPUT_SPECS},
        "operational_features": [vars(f) for f in OPERATIONAL_FEATURES],
        "excluded_telemetry_fields": EXCLUDED_TELEMETRY_FIELDS,
        "hybrid_forbidden_patterns": [p.pattern for p in HYBRID_FORBIDDEN],
        "note": "7B forbidden lists (QASPER + RAGTruth) also apply; '^op_' is waived only for the registered op_* features"})
    srcs = load_sources(Path(hx["sources_file"]))
    groups = {(s["task_type"], s.get("source"), _context_hash(s)) for s in srcs if s.get("split") == "train"}
    avail = Counter((t, c) for t, c, _ in groups)
    _dump(out / "source_availability.json", {
        "description": "official-train identical-context groups available per task x corpus (the pilot samples "
                       "from these only; official test sources are never sampled)",
        "groups": {f"{t}|{c}": n for (t, c), n in sorted(avail.items())},
        "official_test_sources_excluded": sum(s.get("split") == "test" for s in srcs)})
    return [out / g for g in GENERATED]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    for p in write(yaml.safe_load(a.config.read_text(encoding="utf-8")), a.out):
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
