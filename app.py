"""CX Support Copilot — Streamlit test UI."""

from __future__ import annotations

import json
import sys
import uuid
from functools import lru_cache
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.checkpointer import get_checkpointer
from src.graph import build_graph
from src.tools import case_lookup, load_cases_df


@lru_cache(maxsize=1)
def get_graph():
    return build_graph(checkpointer=get_checkpointer())


def run_workflow(case_id: str, thread_id: str) -> dict:
    graph = get_graph()
    config = {"configurable": {"thread_id": thread_id}}
    graph.invoke({"case": case_lookup(case_id)}, config=config)
    snap = graph.get_state(config)
    return {
        "values": snap.values if snap else {},
        "paused": bool(snap.next) if snap else False,
        "thread_id": thread_id,
        "case_id": case_id,
    }


def resume_workflow(thread_id: str, decision: str, note: str = "") -> dict:
    graph = get_graph()
    config = {"configurable": {"thread_id": thread_id}}
    graph.update_state(
        config,
        {"approval": {"decision": decision, "reviewer_note": note}},
    )
    graph.invoke(None, config=config)
    snap = graph.get_state(config)
    return {
        "values": snap.values if snap else {},
        "paused": bool(snap.next) if snap else False,
        "thread_id": thread_id,
    }


def main() -> None:
    st.set_page_config(page_title="CX Support Copilot", layout="wide")
    st.title("CX Support Copilot")
    st.caption("Synthetic training prototype — LangGraph + RAG + human approval")

    df = load_cases_df()
    case_ids = df["case_id"].astype(str).tolist()

    if "session" not in st.session_state:
        st.session_state.session = None

    col1, col2 = st.columns([1, 2])
    with col1:
        case_id = st.selectbox("Case ID", case_ids, index=0)
        row = df[df["case_id"] == case_id].iloc[0]
        st.markdown(f"**Product:** {row['product_family']}")
        st.markdown(f"**Severity:** {row['severity']}")
        st.markdown(f"**Channel:** {row['channel']}")
        st.info(str(row["description"]))

        if st.button("Run case", type="primary", use_container_width=True):
            tid = str(uuid.uuid4())
            with st.spinner("Running workflow…"):
                st.session_state.session = run_workflow(case_id, tid)

    with col2:
        sess = st.session_state.session
        if not sess:
            st.markdown("Select a case and click **Run case** to start.")
            return

        values = sess.get("values") or {}
        st.markdown(f"**Thread:** `{sess['thread_id']}`")

        action = values.get("approval_action", "")
        if sess.get("paused"):
            label = "escalation" if action == "escalation" else "case status update"
            st.warning(f"Paused — approve or reject proposed **{label}**.")
        else:
            st.success("Workflow complete")

        tabs = st.tabs(["Response", "Classification", "Knowledge & SLA", "Actions"])

        with tabs[0]:
            st.text_area("Final output", values.get("final_response") or "(waiting for approval)", height=280)

        with tabs[1]:
            st.json(values.get("classification") or {})
            st.markdown(f"**Route:** `{values.get('route', 'n/a')}`")

        with tabs[2]:
            st.markdown("**Article IDs:** " + ", ".join(sorted(set(values.get("source_article_ids") or []))) or "—")
            for snip in values.get("knowledge_snippets") or []:
                with st.expander(f"[{snip.get('article_id')}] {snip.get('title')} — {snip.get('section')}"):
                    st.write(snip.get("content", ""))
            st.subheader("SLA")
            st.json(values.get("sla_result") or {})

        with tabs[3]:
            st.subheader("Escalation draft")
            st.json(values.get("escalation_proposal") or {"note": "None"})
            st.subheader("Case update draft")
            st.json(values.get("case_update_proposal") or {"note": "None"})
            st.subheader("Simulated update result")
            st.json(values.get("case_update_result") or {})

        if sess.get("paused"):
            st.divider()
            st.subheader("Human review")
            note = st.text_input("Reviewer note (optional)")
            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("Approve", use_container_width=True):
                    with st.spinner("Resuming…"):
                        st.session_state.session = {
                            **resume_workflow(sess["thread_id"], "approved", note),
                            "case_id": sess["case_id"],
                        }
                    st.rerun()
            with b2:
                if st.button("Reject", use_container_width=True):
                    with st.spinner("Resuming…"):
                        st.session_state.session = {
                            **resume_workflow(sess["thread_id"], "rejected", note),
                            "case_id": sess["case_id"],
                        }
                    st.rerun()
            with b3:
                if st.button("Need more info", use_container_width=True):
                    with st.spinner("Resuming…"):
                        st.session_state.session = {
                            **resume_workflow(sess["thread_id"], "need_more_info", note),
                            "case_id": sess["case_id"],
                        }
                    st.rerun()

        if st.button("Clear session"):
            st.session_state.session = None
            st.rerun()


if __name__ == "__main__":
    main()