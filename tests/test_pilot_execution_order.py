"""Milestone 7I: task-balanced, reproducible pilot execution order.

The order decides only WHEN each planned request is sent: the 180 sources, their partitions and context groups
are untouched. No network: the "real" path uses ``OpenAIProvider`` on the fake in-memory client of
``tests.test_hybrid_pilot_runner``; every run folder and ledger lives under ``tmp_path``.
"""

from __future__ import annotations

import collections
import copy
import json
import random
from pathlib import Path

import pytest

from src.experiments.hybrid import pilot_runner as pr
from src.experiments.hybrid.experiment_spec import (EXECUTION_ORDER_RULE, execution_order, load_sources,
                                                    order_items, plan_pilot)
from tests.test_hybrid_pilot_runner import (ENV, SMOKE, approve, cfg, ok, pilot_bounds, real,  # noqa: F401
                                            run)

STORED_PILOT_DRY_RUN = Path("results/experiments/hybrid/dry_run/hybrid_dryrun_pilot_20261215T210044Z_099beb")


def keys_of(items):
    return [(i["task_type"], i["source_id"], int(i["slot"])) for i in items]


def worst_prefix_spread(keys):
    """Largest (max - min) per-task count over all prefixes: 1 means perfectly interleaved."""
    tasks = sorted({k[0] for k in keys})
    counts, worst = collections.Counter(), 0
    for k in keys:
        counts[k[0]] += 1
        worst = max(worst, max(counts[t] for t in tasks) - min(counts[t] for t in tasks))
    return worst


def sent_keys(folder):
    """Keys of the requests in the order they were FIRST sent (intents.jsonl), and all (request_id, round)."""
    reqs = {r["request_id"]: r for r in map(json.loads, Path(folder, "requests.jsonl").read_text().splitlines())}
    intents = [json.loads(x) for x in Path(folder, "intents.jsonl").read_text().splitlines()]
    first, seen = [], set()
    for i in intents:
        if i["request_id"] not in seen:
            seen.add(i["request_id"])
            r = reqs[i["request_id"]]
            first.append((r["task_type"], r["source_id"], r["slot"]))
    return first, [(i["request_id"], i["round"]) for i in intents]


def manifest(folder):
    return json.loads(Path(folder, "source_manifest.json").read_text())


def audit_check(folder, sources_file, name):
    a = pr.audit_run(Path(folder), Path(sources_file), env=ENV)
    return [c for c in a["checks"] if c["check"] == name], a


# ------------------------------------------------------------------ the project's 180-source plan
def test_project_plan_is_unchanged_and_its_order_is_a_balanced_permutation(reference_pilot_config):
    project_config = reference_pilot_config                                 # 3 retries, closed gates (099beb)
    spec, settings, sources_file = pr.load_settings(project_config)
    plan = plan_pilot(spec, load_sources(sources_file))
    assert pr.spec_hash(spec, settings)[:6] == "099beb"                    # same sample + request definition
    if STORED_PILOT_DRY_RUN.exists():                                       # the 7H-reviewed manifest, read only
        assert json.loads(json.dumps(plan)) == manifest(STORED_PILOT_DRY_RUN)
    eo = execution_order(plan)
    keys = [tuple(k) for k in eo["keys"]]
    assert eo["rule"] == EXECUTION_ORDER_RULE and eo["seed"] == 42 and eo["n_items"] == 180
    assert sorted(keys) == sorted(keys_of(plan["items"])) and len(set(keys)) == 180
    assert worst_prefix_spread(keys) <= 1                                   # every prefix: tasks differ by <= 1
    assert worst_prefix_spread(keys_of(plan["items"])) == 60                # the old (plan) order: one task at a time
    assert {k[0] for k in keys[:3]} == {"QA", "Summary", "Data2txt"}
    # the manifest a 7I pilot run writes = the plan, unchanged, plus the order
    ctx = pr.mode_context(project_config, "pilot")
    m = pr.manifest_for(plan, ctx)
    assert {k: v for k, v in m.items() if k != "execution_order"} == plan and m["execution_order"] == eo
    # partitions are spread too (by the seeded hash, not by any label): no partition is sent last en bloc
    part = {(i["task_type"], i["source_id"], i["slot"]): i["pilot_partition"] for i in plan["items"]}
    first_half = collections.Counter(part[k] for k in keys[:90])
    assert all(first_half[p] > 0 for p in ("train", "validation", "test"))


def test_order_is_reproducible_seeded_and_independent_of_input_order(project_config):
    spec, _, sources_file = pr.load_settings(project_config)
    plan = plan_pilot(spec, load_sources(sources_file))
    a, b = execution_order(plan), execution_order(copy.deepcopy(plan))
    assert a == b and a["keys_sha256"] == b["keys_sha256"]
    shuffled = copy.deepcopy(plan)
    random.Random(7).shuffle(shuffled["items"])
    assert execution_order(shuffled) == a                                   # a function of the item set + seed
    other = execution_order(plan, seed=43)
    assert other["keys"] != a["keys"] and sorted(map(tuple, other["keys"])) == sorted(map(tuple, a["keys"]))
    assert worst_prefix_spread([tuple(k) for k in other["keys"]]) <= 1
    assert plan_pilot(spec, load_sources(sources_file)) == plan             # planning itself is untouched


def test_order_uses_identity_and_seed_only_never_labels_or_outcomes(project_config):
    spec, _, sources_file = pr.load_settings(project_config)
    plan = plan_pilot(spec, load_sources(sources_file))
    noisy = copy.deepcopy(plan)
    for n, it in enumerate(noisy["items"]):         # change everything except (task, source_id, slot)
        it.update(pilot_partition="test", source_corpus="X", context_group=f"{n:016x}", prompt_sha256="0" * 64,
                  hallucination_labels=[{"label_type": "Evident Conflict"}] * (n % 3), historical_outcome=n % 2)
    assert execution_order(noisy)["keys"] == execution_order(plan)["keys"]


def test_order_items_validates_the_recorded_order():
    items = [{"task_type": t, "source_id": f"{t}{i}", "slot": 0} for t in ("QA", "Summary") for i in range(3)]
    plan = {"seed": 1, "items": items}
    eo = execution_order(plan)
    assert keys_of(order_items(items, eo, key=lambda x: keys_of([x])[0])) == [tuple(k) for k in eo["keys"]]
    assert order_items(items, None) == items                                # pre-7I runs keep plan order
    for bad in ({**eo, "keys": eo["keys"][:-1]}, {**eo, "keys": eo["keys"] + [eo["keys"][0]]},
                {**eo, "keys": eo["keys"][:-1] + [["QA", "QA99", 0]]}):
        with pytest.raises(ValueError):
            order_items(items, bad, key=lambda x: keys_of([x])[0])
    with pytest.raises(ValueError):
        execution_order({"seed": None, "items": items})
    with pytest.raises(ValueError):
        execution_order({"seed": 1, "items": items + items[:1]})            # duplicate item


# ------------------------------------------------------------------ the runner follows and records the order
def test_dry_run_manifest_records_the_order_and_keeps_the_plan(cfg):
    d = pr.dry_run(cfg, env={}, stamp="19990101T000000Z")
    m = manifest(d["folder"])
    spec, _, sources_file = pr.load_settings(cfg)
    plan = json.loads(json.dumps(plan_pilot(spec, load_sources(sources_file))))
    assert {k: v for k, v in m.items() if k != "execution_order"} == plan
    assert m["execution_order"] == json.loads(json.dumps(execution_order(plan)))
    assert json.loads(Path(d["folder"], "run_summary.json").read_text())["api_calls_made"] == 0


def test_real_run_sends_in_the_recorded_order_and_audit_verifies_it(cfg):
    prov, client = real()
    s = run(approve(cfg), prov)
    assert s["status"] == "complete" and len(client.calls) == 12
    m = manifest(s["folder"])
    first, rounds = sent_keys(s["folder"])
    assert first == [tuple(k) for k in m["execution_order"]["keys"]] and worst_prefix_spread(first) <= 1
    assert len(rounds) == len(set(rounds)) == 12
    checks, a = audit_check(s["folder"], cfg["hybrid_experiment"]["sources_file"],
                            "execution_order_reproduced_and_followed")
    assert len(checks) == 1 and checks[0]["ok"] and a["all_passed"]
    assert checks[0]["detail"]["requests_sent"] == 12


def test_a_budget_stop_leaves_the_tasks_balanced(cfg):
    b = pilot_bounds(cfg)                                                    # bounds in sending order
    cap = round(sum(b[:5]) + 0.5 * b[5], 6)                                  # room for exactly 5 first attempts
    prov, client = real([ok(usage=False)] * 20)
    s = run(approve(cfg, max_requests=24, max_cost=cap), prov)
    assert len(client.calls) == 5 and "budget" in (s["stop_reason"] or "")
    first, _ = sent_keys(s["folder"])
    per_task = collections.Counter(k[0] for k in first)
    assert set(per_task) == {"QA", "Summary", "Data2txt"} and max(per_task.values()) - min(per_task.values()) <= 1


def test_interrupted_run_resumes_in_order_without_duplicates(cfg):
    c = approve(cfg, max_requests=40)
    with pytest.raises(KeyboardInterrupt):
        run(c, real([ok(), ok(), ok(), ok(), KeyboardInterrupt()])[0])
    folder = sorted((Path(cfg["hybrid_experiment"]["runner"]["results_dir"]) / "real").iterdir())[0]
    s = run(c, real()[0], resume_dir=folder)                                 # uncertain request kept, not re-sent
    s = run(c, real()[0], resume_dir=folder, retry_uncertain=True)          # documented recovery
    tel = [json.loads(x) for x in Path(folder, "telemetry.jsonl").read_text().splitlines()]
    done = [e["request_id"] for e in tel if e["telemetry"]["request_success"]]
    assert len(done) == len(set(done)) == 12                                # every source once, no duplicate
    first, rounds = sent_keys(folder)
    assert first == [tuple(k) for k in manifest(folder)["execution_order"]["keys"]]
    assert len(rounds) == len(set(rounds)) == 13                            # 12 + the one interrupted round
    checks, a = audit_check(folder, cfg["hybrid_experiment"]["sources_file"], "execution_order_reproduced_and_followed")
    assert checks[0]["ok"] and a["all_passed"]


def test_a_tampered_order_is_refused_on_resume_and_fails_the_audit(cfg):
    c = approve(cfg, max_requests=40)
    with pytest.raises(KeyboardInterrupt):
        run(c, real([ok(), ok(), KeyboardInterrupt()])[0])
    folder = sorted((Path(cfg["hybrid_experiment"]["runner"]["results_dir"]) / "real").iterdir())[0]
    m = manifest(folder)
    k = m["execution_order"]["keys"]
    k[-1], k[-2] = k[-2], k[-1]
    Path(folder, "source_manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
    with pytest.raises(pr.ResumeMismatch, match="execution order"):
        run(c, real()[0], resume_dir=folder, retry_uncertain=True)
    checks, _ = audit_check(folder, cfg["hybrid_experiment"]["sources_file"], "execution_order_reproduced_and_followed")
    assert not checks[0]["ok"] and checks[0]["detail"]["reproduced"] is False


def test_pre_7i_run_without_a_recorded_order_resumes_in_plan_order(cfg):
    """A run folder created before 7I has no execution_order: it keeps the plan order it started with."""
    c = approve(cfg, max_requests=40)
    with pytest.raises(KeyboardInterrupt):
        run(c, real([ok(), ok(), KeyboardInterrupt()])[0])
    folder = sorted((Path(cfg["hybrid_experiment"]["runner"]["results_dir"]) / "real").iterdir())[0]
    m = manifest(folder)
    del m["execution_order"]                                                # what a pre-7I manifest looks like
    Path(folder, "source_manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
    s = run(c, real()[0], resume_dir=folder, retry_uncertain=True)
    assert s["status"] == "complete"
    first, rounds = sent_keys(folder)
    plan_keys = keys_of(m["items"])
    later = first[3:]                                                        # sent by the resumed session
    assert later == [k for k in plan_keys if k not in first[:3]] and len(rounds) == len(set(rounds))
    checks, a = audit_check(folder, cfg["hybrid_experiment"]["sources_file"], "execution_order_reproduced_and_followed")
    assert checks == []                                                      # audited exactly as before 7I


def test_smoke_manifest_format_is_unchanged(cfg):
    d = pr.dry_run(cfg, env={}, stamp="19990101T000000Z", mode=SMOKE)
    m = manifest(d["folder"])
    assert "execution_order" not in m and len(m["items"]) == 3


COMPLETED_RUN = Path("results/experiments/hybrid/real/hybrid_real_pilot_20261215T234144Z_61163c")


def test_real_config_is_the_completed_runs_configuration(project_config, reference_pilot_config):
    """The real config keeps the run's retry choice (max_retries 0): its spec hash is the completed run's
    recorded 61163c, and it plans exactly the same 180 items as the 099beb reference (retries never change
    WHICH sources are sent). Its gates are closed."""
    spec, settings, sources_file = pr.load_settings(project_config)
    ref_spec, _, _ = pr.load_settings(reference_pilot_config)
    assert spec.retry.max_retries == 0 and pr.spec_hash(spec, settings)[:6] == "61163c"
    assert pr.mode_context(project_config).gate.approved is False
    if COMPLETED_RUN.exists():
        cfg = json.loads((COMPLETED_RUN / "config.json").read_text())
        assert cfg["spec_hash"] == pr.spec_hash(spec, settings) and cfg["spec"]["retry"]["max_retries"] == 0
    if sources_file.exists():
        sources = load_sources(sources_file)
        assert plan_pilot(spec, sources) == plan_pilot(ref_spec, sources)
        if COMPLETED_RUN.exists():
            stored = json.loads((COMPLETED_RUN / "source_manifest.json").read_text())
            assert {k: v for k, v in stored.items() if k != "execution_order"} == \
                json.loads(json.dumps(plan_pilot(spec, sources)))
