"""CLI demo: run a case through the copilot with optional HITL resume."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.checkpointer import get_checkpointer
from src.graph import build_graph, get_mermaid_diagram
from src.tools import case_lookup


def run_case(case_id: str, thread_id: str | None, approval_json: str | None) -> None:
    graph = build_graph(checkpointer=get_checkpointer())
    tid = thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": tid}}

    if approval_json:
        approval = json.loads(approval_json)
        graph.update_state(config, {"approval": approval})
        graph.invoke(None, config=config)
    else:
        graph.invoke({"case": case_lookup(case_id)}, config=config)

    snap = graph.get_state(config)
    values = snap.values if snap else {}
    pending = graph.get_state(config)
    interrupted = bool(pending.next) if pending else False

    print(f"\n--- Thread ID: {tid} ---")
    if interrupted:
        action = values.get("approval_action", "escalation")
        print(f"STATUS: Paused for human approval ({action}).")
        if values.get("escalation_proposal"):
            print("Escalation proposal:", json.dumps(values.get("escalation_proposal"), indent=2))
        if values.get("case_update_proposal"):
            print("Case update proposal:", json.dumps(values.get("case_update_proposal"), indent=2))
        print("\nResume examples:")
        print(f'  python run_demo.py --case-id {case_id} --thread-id {tid} --approval \'{{"decision":"approved"}}\'')
        print(f'  python run_demo.py --case-id {case_id} --thread-id {tid} --approval \'{{"decision":"rejected"}}\'')
    else:
        print("STATUS: Complete")
        print(values.get("final_response", "(no response)"))
        cites = values.get("source_article_ids") or []
        if cites:
            print("\nArticle IDs:", sorted(set(cites)))


def main() -> None:
    parser = argparse.ArgumentParser(description="CX Support Copilot demo")
    parser.add_argument("--case-id", default="CASE-1001")
    parser.add_argument("--thread-id", default=None, help="Reuse for checkpoint resume")
    parser.add_argument("--approval", default=None, help='JSON e.g. {"decision":"approved"}')
    parser.add_argument("--mermaid", action="store_true", help="Print workflow diagram")
    args = parser.parse_args()
    if args.mermaid:
        print(get_mermaid_diagram())
        return
    run_case(args.case_id, args.thread_id, args.approval)


if __name__ == "__main__":
    main()