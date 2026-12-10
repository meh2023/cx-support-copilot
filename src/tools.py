"""Simulated enterprise tools — no production integrations."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.state import CaseRecord, EscalationProposal, SLAResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CASES_CSV = PROJECT_ROOT / "data" / "cases.csv"


def load_cases_df() -> pd.DataFrame:
    return pd.read_csv(CASES_CSV)


def case_lookup(case_id: str) -> dict:
    """Look up synthetic case by ID. Raises ValueError if not found."""
    df = load_cases_df()
    row = df[df["case_id"] == case_id]
    if row.empty:
        raise ValueError(f"Case {case_id} not found in synthetic dataset.")
    rec = row.iloc[0].to_dict()
    case = CaseRecord(
        case_id=str(rec["case_id"]),
        customer_segment=str(rec["customer_segment"]),
        product_family=str(rec["product_family"]),
        severity=int(rec["severity"]),
        channel=str(rec["channel"]),
        description=str(rec["description"]),
        created_at=str(rec["created_at"]),
        sla_target_hours=float(rec["sla_target_hours"]),
        status=str(rec["status"]),
        customer_name=rec.get("customer_name") if pd.notna(rec.get("customer_name")) else None,
        contact_email=rec.get("contact_email") if pd.notna(rec.get("contact_email")) else None,
    )
    return case.model_dump()


def _parse_iso(ts: str) -> datetime:
    ts = ts.strip()
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    return datetime.fromisoformat(ts).astimezone(timezone.utc)


def sla_reference_time() -> datetime:
    """Fixed clock for repeatable demos (override with SLA_REFERENCE_ISO in .env)."""
    import os

    from dotenv import load_dotenv

    load_dotenv()
    raw = os.getenv("SLA_REFERENCE_ISO", "2025-11-20T14:00:00+00:00")
    return _parse_iso(raw)


def sla_lookup(case_id: str, reference_time: datetime | None = None) -> dict:
    """Compute SLA remaining from synthetic timestamps."""
    case = case_lookup(case_id)
    ref = reference_time or sla_reference_time()
    created = _parse_iso(case["created_at"])
    elapsed_h = max(0.0, (ref - created).total_seconds() / 3600.0)
    target = float(case["sla_target_hours"])
    remaining = target - elapsed_h
    if remaining <= 0:
        risk = "breached"
        note = "SLA target has been exceeded; prioritize response and escalation review."
    elif remaining <= target * 0.25:
        risk = "warning"
        note = "Less than 25% of SLA window remains."
    else:
        risk = "none"
        note = "Within SLA window."

    result = SLAResult(
        case_id=case_id,
        sla_target_hours=target,
        hours_elapsed=round(elapsed_h, 2),
        hours_remaining=round(remaining, 2),
        breach_risk=risk,
        policy_note=note,
    )
    return result.model_dump()


def knowledge_search(query: str, product_family: str | None = None, k: int = 4) -> list[dict]:
    """Simulated knowledge search tool — wraps RAG retrieval with article metadata."""
    from src.rag import retrieve_for_case

    return retrieve_for_case(query=query, product_family=product_family, k=k)


def prepare_case_update(case_id: str, new_status: str) -> dict:
    """Prepare case status change — does not write until human approval."""
    case = case_lookup(case_id)
    from src.state import CaseUpdateProposal

    proposal = CaseUpdateProposal(
        case_id=case_id,
        previous_status=str(case["status"]),
        proposed_status=new_status,
        requires_approval=True,
        status="draft",
    )
    return proposal.model_dump()


def prepare_escalation(
    case_id: str,
    reason: str,
    proposed_tier: str = "Tier 2 Engineering",
    summary: str = "",
) -> dict:
    """
    Prepare escalation payload only — does NOT mark escalation as completed.
    """
    case = case_lookup(case_id)
    sev = int(case["severity"])
    if not summary:
        summary = (
            f"Case {case_id} ({case['product_family']}): {reason}. "
            f"Customer segment: {case['customer_segment']}. Severity {sev}."
        )
    proposal = EscalationProposal(
        case_id=case_id,
        proposed_tier=proposed_tier,
        reason=reason,
        summary_for_manager=summary,
        requires_approval=True,
        status="draft",
    )
    return proposal.model_dump()


def apply_approved_case_update(case_id: str, new_status: str) -> dict:
    """
    Simulated mutation after human approval — returns what WOULD be written.
    Does not modify CSV on disk unless explicitly used in approved demo path.
    """
    case = case_lookup(case_id)
    return {
        "simulated_update": True,
        "case_id": case_id,
        "previous_status": case["status"],
        "new_status": new_status,
        "message": "Simulated case update recorded (no production system).",
    }


def tools_as_langchain():
    """Optional LangChain tool wrappers for notebook demos."""
    from langchain_core.tools import tool

    @tool
    def lookup_case(case_id: str) -> str:
        """Retrieve synthetic case details by case ID."""
        return json.dumps(case_lookup(case_id), indent=2)

    @tool
    def check_sla(case_id: str) -> str:
        """Check SLA breach risk for a case ID."""
        return json.dumps(sla_lookup(case_id), indent=2)

    @tool
    def draft_escalation(case_id: str, reason: str) -> str:
        """Draft an escalation proposal requiring human approval."""
        return json.dumps(prepare_escalation(case_id, reason=reason), indent=2)

    @tool
    def search_knowledge(query: str, product_family: str = "") -> str:
        """Search troubleshooting KB and return snippets with article IDs."""
        pf = product_family or None
        return json.dumps(knowledge_search(query, pf, k=4), indent=2)

    return [lookup_case, check_sla, draft_escalation, search_knowledge]