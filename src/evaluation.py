"""Batch evaluation with scoring against test expectations."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from src.checkpointer import get_checkpointer
from src.graph import build_graph
from src.tools import case_lookup

ROOT = Path(__file__).resolve().parent.parent
SHEET = ROOT / "evaluation" / "evaluation_sheet.csv"
EXPECTATIONS = ROOT / "evaluation" / "test_expectations.csv"
REPORT = ROOT / "evaluation" / "evaluation_report.md"


def run_case(graph, case_id: str, auto_approve: bool) -> dict:
    config = {"configurable": {"thread_id": f"eval-{case_id}-{time.time_ns()}"}}
    t0 = time.perf_counter()
    graph.invoke({"case": case_lookup(case_id)}, config=config)
    snap = graph.get_state(config)
    while snap and snap.next and auto_approve:
        graph.update_state(
            config,
            {"approval": {"decision": "approved", "reviewer_note": "auto-eval"}},
        )
        graph.invoke(None, config=config)
        snap = graph.get_state(config)
    elapsed = time.perf_counter() - t0
    v = snap.values if snap else {}
    cites = sorted(set(v.get("source_article_ids") or []))
    return {
        "case_id": case_id,
        "urgency": (v.get("classification") or {}).get("urgency"),
        "route": v.get("route"),
        "article_ids": "|".join(cites) if cites else "",
        "citation_count": len(cites),
        "had_kb_citation": bool(cites),
        "awaiting_human_end": bool(snap.next) if snap else False,
        "latency_sec": round(elapsed, 3),
        "escalation_status": (v.get("escalation_proposal") or {}).get("status"),
        "case_update_status": (v.get("case_update_proposal") or {}).get("status"),
        "final_preview": (v.get("final_response") or "")[:160],
    }


def score_results(results: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    merged = results.merge(expected, on="case_id", how="left")
    merged["route_match"] = merged["route"] == merged["expected_route"]
    merged["citations_ok"] = merged["citation_count"] >= merged["expected_min_citations"]
    merged["completed"] = ~merged["awaiting_human_end"]
    merged["pass"] = merged["route_match"] & merged["citations_ok"] & merged["completed"]
    return merged


def write_report(scored: pd.DataFrame) -> None:
    total = len(scored)
    passed = int(scored["pass"].sum())
    lines = [
        "# Evaluation report",
        "",
        f"**Cases:** {total} | **Passed:** {passed} | **Pass rate:** {passed / total * 100:.1f}%",
        "",
        "## Metrics",
        f"- Route accuracy: {scored['route_match'].mean() * 100:.1f}%",
        f"- Citation threshold met: {scored['citations_ok'].mean() * 100:.1f}%",
        f"- Completed without stuck interrupt: {scored['completed'].mean() * 100:.1f}%",
        f"- Mean latency (s): {scored['latency_sec'].mean():.3f}",
        "",
        "## Failures",
    ]
    fails = scored[~scored["pass"]][["case_id", "route", "expected_route", "citation_count", "expected_min_citations", "notes"]]
    if fails.empty:
        lines.append("_None — all checks passed._")
    else:
        lines.append("```")
        lines.append(fails.to_string(index=False))
        lines.append("```")
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def run_batch(case_ids: list[str] | None = None, auto_approve: bool = True) -> pd.DataFrame:
    graph = build_graph(checkpointer=get_checkpointer())
    df = pd.read_csv(ROOT / "data" / "cases.csv")
    if case_ids is None:
        case_ids = df["case_id"].astype(str).tolist()
    rows = [run_case(graph, cid, auto_approve) for cid in case_ids]
    return pd.DataFrame(rows)


def main() -> None:
    out = run_batch()
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(SHEET, index=False)

    if EXPECTATIONS.exists():
        exp = pd.read_csv(EXPECTATIONS)
        scored = score_results(out, exp)
        scored.to_csv(ROOT / "evaluation" / "evaluation_scored.csv", index=False)
        write_report(scored)
        print(f"Wrote {REPORT}")
        print(f"Pass rate: {scored['pass'].mean() * 100:.1f}%")

    print(f"Wrote {SHEET}")
    print(out[["case_id", "route", "citation_count", "latency_sec"]].to_string(index=False))


if __name__ == "__main__":
    main()