"""Local Streamlit app for blind human annotation of the real hybrid pilot (Milestone 7N).

Launch it with the launcher, which binds to 127.0.0.1 and turns usage statistics off:

    python -m src.experiments.hybrid.annotation_app_launch --role primary
    python -m src.experiments.hybrid.annotation_app_launch --role secondary --port 8502

All file access goes through ``annotation_app_core.AnnotationSession`` (and from there through the 7M
``AnnotationWorkspace``). This module makes no network request and imports no provider SDK. It refuses to run unless
the server is bound to 127.0.0.1 and usage statistics are off.
"""

from __future__ import annotations

import argparse
import html
import os
import sys
from pathlib import Path

import streamlit as st

# Allow ``streamlit run src/experiments/hybrid/annotation_app.py`` from the project root.
_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.experiments.hybrid.annotation_app_core import (CATEGORIES, DECISIONS, DEFAULT_OUT_DIR,  # noqa: E402
                                                        DEFAULT_RUN_DIR, AnnotationSession, AppError,
                                                        AssistError, find_occurrences, locate_span,
                                                        make_span, span_warnings)

LOOPBACK = "127.0.0.1"
CAT_COLOURS = {"unsupported": "#fde68a", "contradicts_context": "#fecaca", "potentially_true_unsupported": "#bfdbfe"}
DECISION_LABELS = {"hallucinated": "Hallucinated (≥ 1 span)", "not_hallucinated": "Not hallucinated",
                   "not_assessable": "Not assessable (excluded)"}
CATEGORY_HELP = {"unsupported": "not stated in, and not inferable from, the context",
                 "contradicts_context": "conflicts with the context (quote the conflicting passage)",
                 "potentially_true_unsupported": "not in the context but plausibly true world knowledge"}


# ------------------------------------------------------------------------------------------------ config
def _args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["primary", "secondary"], default=os.environ.get("ANNOTATION_APP_ROLE"))
    ap.add_argument("--run-dir", default=os.environ.get("ANNOTATION_APP_RUN_DIR", str(DEFAULT_RUN_DIR)))
    ap.add_argument("--out-dir", default=os.environ.get("ANNOTATION_APP_OUT_DIR", str(DEFAULT_OUT_DIR)))
    a, _ = ap.parse_known_args(sys.argv[1:])
    return a


def _guard_local_only() -> None:
    addr = st.get_option("server.address")
    stats = st.get_option("browser.gatherUsageStats")
    if addr != LOOPBACK or stats:
        st.error(f"Refusing to run: the server must be bound to {LOOPBACK} with usage statistics off "
                 f"(server.address={addr!r}, browser.gatherUsageStats={stats!r}). "
                 "Start the app with `python -m src.experiments.hybrid.annotation_app_launch`.")
        st.stop()


# ------------------------------------------------------------------------------------------------ rendering helpers
def highlight(text: str, spans: list[dict]) -> str:
    """Response text with spans marked (HTML-escaped; overlapping spans are drawn in order)."""
    out, pos = [], 0
    for s in sorted(spans, key=lambda x: (x["start"], x["end"])):
        if s["start"] < pos:
            continue
        out.append(html.escape(text[pos:s["start"]]))
        colour = CAT_COLOURS.get(s.get("category"), "#d9f99d")
        title = html.escape(s.get("category") or "supported")
        out.append(f'<mark style="background:{colour};padding:0 2px;border-radius:3px" title="{title}">'
                   f'{html.escape(text[s["start"]:s["end"]])}</mark>')
        pos = s["end"]
    out.append(html.escape(text[pos:]))
    return ('<div style="white-space:pre-wrap;font-size:0.97rem;line-height:1.55;font-family:inherit">'
            + "".join(out) + "</div>")


def pre(text: str) -> str:
    return ('<div style="white-space:pre-wrap;font-size:0.93rem;line-height:1.5;font-family:inherit">'
            + html.escape(text or "") + "</div>")


def span_label(s: dict) -> str:
    t = s["text"] if len(s["text"]) <= 70 else s["text"][:67] + "…"
    return f"[{s['start']}–{s['end']}] {s['category']}: “{t}”"


# ------------------------------------------------------------------------------------------------ session
def _session(args: argparse.Namespace) -> AnnotationSession | None:
    if "session" not in st.session_state:
        try:
            st.session_state.session = AnnotationSession(Path(args.run_dir), Path(args.out_dir), args.role)
        except (ValueError, OSError) as e:                     # AssistError, AppError, ValidationError
            hint = (" Use Python 3.10-3.12: Python 3.13 changes docstring whitespace, so the stored batch manifest "
                    "cannot be reproduced." if "not reproduced" in str(e) and sys.version_info >= (3, 13) else "")
            st.error(f"Cannot open the annotation workspace: {e}.{hint}")
            return None
    return st.session_state.session


def _go(sess: AnnotationSession, aid: str) -> None:
    st.session_state.current = aid
    sess.save_position(aid)


def _login(sess: AnnotationSession) -> bool:
    if sess.annotator_id:
        return True
    st.title("Annotation — " + ("primary annotator" if sess.role == "primary" else "second annotator"))
    st.write("Enter your **pseudonymous** annotator ID (for example `A1`). It is stored with every annotation you "
             "lock. Use the same ID every time you return; do not use your real name.")
    with st.form("login"):
        aid = st.text_input("Annotator ID", key="login_id")
        ok = st.form_submit_button("Start")
    if ok:
        try:
            sess.set_annotator(aid)
            st.session_state.current = sess.resume_position()
            st.rerun()
        except AppError as e:
            st.error(str(e))
    return False


# ------------------------------------------------------------------------------------------------ sidebar
def _sidebar(sess: AnnotationSession) -> None:
    sb = st.sidebar
    sb.markdown(f"**Workspace:** `{sess.role}`  \n**Annotator:** `{sess.annotator_id}`")
    pr = sess.progress()
    sb.progress(pr["completed"] / pr["total"] if pr["total"] else 0.0,
                text=f"{pr['completed']} locked · {pr['remaining']} remaining of {pr['total']}")
    cur = st.session_state.current
    groups = list(sess.groups)
    label = "Batch" if sess.role == "primary" else "Set"
    g = sb.selectbox(label, groups, index=groups.index(sess.group_of[cur]), key=f"group_sel::{cur}",
                     format_func=lambda x: f"{x} — {pr['groups'][x]['completed']}/{pr['groups'][x]['total']} locked")
    if g != sess.group_of[cur]:
        ids = sess.groups[g]
        done = sess.locked_ids()
        _go(sess, next((i for i in ids if i not in done), ids[0]))
        st.rerun()
    done = sess.locked_ids()
    ids = sess.groups[g]
    choice = sb.radio("Items", ids, index=ids.index(cur), key=f"item_sel::{cur}",
                      format_func=lambda i: f"{'🔒' if i in done else '○'} {ids.index(i) + 1:02d} · "
                                            f"{sess.ws.items[i]['task_type']} · {i[4:12]}")
    if choice != cur:
        _go(sess, choice)
        st.rerun()
    if sb.button("Go to next unlocked item", use_container_width=True):
        nxt = sess.next_unlocked(cur)
        if nxt:
            _go(sess, nxt)
            st.rerun()
        else:
            sb.success("All items in this workspace are locked.")
    sb.caption("🔒 locked (final) · ○ open. Drafts of open items are saved automatically and restored when you "
               "return.")


# ------------------------------------------------------------------------------------------------ main panes
def _source_and_response(item: dict, spans: list[dict]) -> None:
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Source context")
        if item.get("question"):
            st.markdown(f"**Question:** {html.escape(item['question'])}", unsafe_allow_html=True)
        with st.container(height=520, border=True):
            st.markdown(pre(item.get("context_text") or "(no context text)"), unsafe_allow_html=True)
            if item.get("structured_data") is not None:
                st.markdown("**Structured data**")
                st.json(item["structured_data"], expanded=True)
        with st.expander("Full task prompt sent to the generator"):
            st.markdown(pre(item["instruction_prompt"]), unsafe_allow_html=True)
    with right:
        st.subheader("Generated response")
        st.caption(f"{len(item['response_text'])} characters · marked spans are highlighted "
                   "(yellow unsupported · red contradicts · blue potentially true)")
        with st.container(height=520, border=True):
            st.markdown(highlight(item["response_text"], spans), unsafe_allow_html=True)


def _locked_view(sess: AnnotationSession, aid: str, item: dict) -> None:
    info = sess.own_record(aid)
    a = info["record"]["annotation"]
    st.success(f"🔒 **Locked.** Your annotation of `{aid}` was saved and locked at {info['locked_at']}. "
               f"It can no longer be modified.  \nRecord sha256 `{info['record_sha256']}`")
    _source_and_response(item, a["spans"])
    st.markdown("#### Your locked annotation")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Decision", a["decision"])
    c2.metric("Incorrect refusal", "yes" if a["incorrect_refusal"] else "no")
    c3.metric("Truncated", "yes" if a["truncated"] else "no")
    c4.metric("Confidence", a["confidence"] or "—")
    for s in a["spans"]:
        st.markdown(f"- {html.escape(span_label(s))}" + (f"  \n  evidence: _{html.escape(s['context_evidence'])}_"
                                                        if s.get("context_evidence") else ""),
                    unsafe_allow_html=True)
    if a.get("notes"):
        st.markdown(f"**Explanation:** {html.escape(a['notes'])}", unsafe_allow_html=True)
    if sess.role == "primary":
        _proposal_panel(sess, aid, item)


def _proposal_panel(sess: AnnotationSession, aid: str, item: dict) -> None:
    st.divider()
    st.markdown("#### AI proposal (advisory, not ground truth)")
    status = sess.proposal_status(aid)
    key = f"shown_proposal::{aid}"
    if status == "no_proposal":
        st.info("No sealed AI proposal exists for this item.")
        return
    if status == "reveal_not_approved":
        st.info("A sealed AI proposal exists for this item. It stays sealed: AI-versus-human comparison has not "
                "been approved yet.")
        return
    if status == "held_for_second_annotator":
        st.info("This proposal stays sealed for now (protocol hold). It can be revealed later.")
        return
    label = "Reveal AI proposal (logged)" if status == "available" else "Show revealed AI proposal (logged)"
    if key not in st.session_state and st.button(label, key=f"reveal::{aid}"):
        try:
            st.session_state[key] = sess.reveal(aid) if status == "available" else sess.revealed(aid)
        except (AppError, AssistError) as e:
            st.error(str(e))
            return
    shown = st.session_state.get(key)
    if not shown:
        return
    p, comp = shown["proposal"], shown["comparison"] or {}
    st.warning("Your locked annotation above is final and is not changed by this proposal. The comparison is "
               "stored separately from human labels.")
    c1, c2, c3 = st.columns(3)
    c1.metric("AI decision", p["decision"])
    c2.metric("Decision matches yours", "yes" if comp.get("decision_match") else "no")
    c3.metric("Span char F1", comp.get("span_char_f1", "—"))
    st.markdown(highlight(item["response_text"], p["spans"] + p.get("supported_spans", [])), unsafe_allow_html=True)
    for s in p["spans"]:
        st.markdown(f"- {html.escape(span_label(s))}", unsafe_allow_html=True)
    st.markdown(f"**AI rationale:** {html.escape(p['rationale'])}", unsafe_allow_html=True)


def _editor(sess: AnnotationSession, aid: str, item: dict) -> None:
    resp = item["response_text"]
    skey = f"spans::{aid}"
    if skey not in st.session_state:
        st.session_state[skey] = sess.load_draft(aid)["spans"]
        st.session_state[f"draft::{aid}"] = sess.load_draft(aid)
    draft0 = st.session_state[f"draft::{aid}"]
    spans = st.session_state[skey]
    _source_and_response(item, spans)

    st.markdown("#### Your annotation")
    c1, c2 = st.columns([3, 2])
    with c1:
        decision = st.radio("Overall decision", DECISIONS, horizontal=True, key=f"decision::{aid}",
                            index=DECISIONS.index(draft0["decision"]) if draft0["decision"] else None,
                            format_func=DECISION_LABELS.get)
    with c2:
        f1, f2, f3 = st.columns(3)
        refusal = f1.checkbox("Incorrect refusal", value=draft0["incorrect_refusal"], key=f"refusal::{aid}")
        truncated = f2.checkbox("Truncated", value=draft0["truncated"], key=f"trunc::{aid}")
        conf_opts = [None, 1, 2, 3]
        confidence = f3.selectbox("Confidence", conf_opts, index=conf_opts.index(draft0["confidence"]),
                                  key=f"conf::{aid}", format_func=lambda x: "—" if x is None else str(x))

    st.markdown("**Spans** (only with decision *hallucinated*)")
    for k, s in enumerate(list(spans)):
        a, b = st.columns([12, 1])
        a.markdown(f"<span style='background:{CAT_COLOURS[s['category']]};padding:1px 4px;border-radius:3px'>"
                   f"{html.escape(span_label(s))}</span>"
                   + (f"<br><small>evidence ({html.escape(s.get('context_evidence_location') or '—')}): "
                      f"{html.escape(s['context_evidence'])}</small>" if s.get("context_evidence") else ""),
                   unsafe_allow_html=True)
        if b.button("✕", key=f"rm::{aid}::{k}::{s['start']}::{s['end']}", help="remove span"):
            spans.pop(k)
            st.rerun()
    with st.expander("➕ Add a span", expanded=decision == "hallucinated" and not spans):
        n = st.session_state.get(f"nspan::{aid}", 0)
        t = st.text_area("Exact span text, copied from the response", key=f"sp_text::{aid}::{n}", height=68)
        occ = find_occurrences(resp, t) if t else []
        cc1, cc2 = st.columns(2)
        occurrence = cc1.number_input("Occurrence", min_value=1, max_value=max(1, len(occ)), value=1, step=1,
                                      key=f"sp_occ::{aid}::{n}",
                                      help="If the text appears more than once, which occurrence you mean")
        category = cc2.selectbox("Category", CATEGORIES, key=f"sp_cat::{aid}::{n}",
                                 format_func=lambda c: f"{c} — {CATEGORY_HELP[c]}")
        if t:
            st.caption(f"found {len(occ)} time(s) in the response" if occ else "⚠️ not found verbatim in the response")
        ev = st.text_area("Context evidence (verbatim quote; required for contradicts_context)",
                          key=f"sp_ev::{aid}::{n}", height=68)
        cc3, cc4 = st.columns(2)
        loc = cc3.text_input("Evidence location (e.g. passage 2 or a field path)", key=f"sp_loc::{aid}::{n}")
        note = cc4.text_input("Span note (optional)", key=f"sp_note::{aid}::{n}")
        if st.button("Add span", key=f"sp_add::{aid}::{n}"):
            try:
                s0, e0 = locate_span(resp, t, int(occurrence))
                new = make_span(resp, s0, e0, category, ev, loc, note)
                if any((x["start"], x["end"], x["category"]) == (new["start"], new["end"], new["category"])
                       for x in spans):
                    raise AppError("this span is already marked")
                spans.append(new)
                st.session_state[f"nspan::{aid}"] = n + 1
                st.rerun()
            except AppError as e:
                st.error(str(e))

    notes = st.text_area("Explanation (why you decided this; stored as the record's notes)",
                         value=draft0["notes"], key=f"notes::{aid}", height=90)
    draft = {"decision": decision, "spans": list(spans), "incorrect_refusal": refusal, "truncated": truncated,
             "confidence": confidence, "notes": notes}
    if draft != st.session_state.get(f"saved_draft::{aid}"):
        sess.save_draft(aid, draft)                      # atomic; restored on resume
        st.session_state[f"saved_draft::{aid}"] = draft
    for w in span_warnings(item, spans):
        st.warning(w)

    problem = None
    try:
        sess.build_record(aid, draft)
    except AppError as e:
        problem = str(e)
    if problem:
        st.caption(f"Not ready to lock: {problem}")
    confirm = st.checkbox("I have finished this item. Lock it: a locked annotation can never be edited.",
                          key=f"confirm::{aid}")
    if st.button("Save & Next ▶", type="primary", disabled=bool(problem) or not confirm, key=f"save::{aid}"):
        try:
            res = sess.lock(aid, draft)
        except (AppError, AssistError) as e:
            st.error(f"Not locked: {e}")
            return
        st.session_state.flash = (f"🔒 Locked `{aid}` at {res['locked_at']} · record sha256 "
                                  f"`{res['record_sha256'][:16]}…`")
        st.session_state.last_locked = aid
        nxt = sess.next_unlocked(aid)
        _go(sess, nxt or aid)
        st.rerun()


# ------------------------------------------------------------------------------------------------ page
def main() -> None:
    args = _args()
    st.set_page_config(page_title=f"Annotation ({args.role or '?'})", layout="wide")
    _guard_local_only()
    if args.role not in ("primary", "secondary"):
        st.error("Start the app with --role primary or --role secondary.")
        st.stop()
    sess = _session(args)
    if sess is None or not _login(sess):
        st.stop()
    if "current" not in st.session_state:
        st.session_state.current = sess.resume_position()
    _sidebar(sess)
    aid = st.session_state.current
    item = sess.item(aid)
    pos = sess.order.index(aid)
    grp = sess.group_of[aid]
    if st.session_state.get("flash"):
        st.success(st.session_state.pop("flash"))
        last = st.session_state.get("last_locked")
        if sess.role == "primary" and last and st.button(f"View your locked {last} and its AI proposal"):
            _go(sess, last)
            st.rerun()

    h1, h2, h3 = st.columns([6, 1, 1])
    h1.markdown(f"### `{aid}` · {item['task_type']}  \n<small>{grp} · item {sess.groups[grp].index(aid) + 1} of "
                f"{len(sess.groups[grp])} · {pos + 1} of {len(sess.order)} overall</small>", unsafe_allow_html=True)
    if h2.button("◀ Previous", disabled=pos == 0, use_container_width=True):
        _go(sess, sess.neighbour(aid, -1))
        st.rerun()
    if h3.button("Next ▶", disabled=pos == len(sess.order) - 1, use_container_width=True,
                 help="Move on without locking (your draft is kept)"):
        _go(sess, sess.neighbour(aid, +1))
        st.rerun()

    if sess.is_locked(aid):
        _locked_view(sess, aid, item)
    else:
        _editor(sess, aid, item)


main()
