"""LangGraph CX copilot workflow with conditional routing and HITL."""

from __future__ import annotations

from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from src.classification import classify_case
from src.masking import mask_sensitive_text
from src.rag import generate_grounded_recommendation
from src.state import CopilotState
ROOT = Path(__file__).resolve().parent.parent

from src.tools import (
    apply_approved_case_update,
    case_lookup,
    knowledge_search,
    prepare_case_update,
    prepare_escalation,
    sla_lookup,
)


def node_intake(state: CopilotState) -> CopilotState:
    case = state.get("case")
    if not case:
        cid = state.get("case_id")  # type: ignore
        if cid:
            case = case_lookup(str(cid))
    if not case:
        return {"error": "No case provided.", "awaiting_human": False}
    masked = mask_sensitive_text(str(case.get("description", "")))
    return {
        "case": case,
        "case_masked_description": masked,
        "tool_log": [f"intake: loaded {case['case_id']}"],
        "awaiting_human": False,
    }


def node_classification(state: CopilotState) -> CopilotState:
    if state.get("error"):
        return {}
    case = state["case"]
    desc = state.get("case_masked_description") or case.get("description", "")
    clf = classify_case(desc, case)
    return {
        "classification": clf,
        "tool_log": [f"classification: {clf['issue_category']} / {clf['urgency']}"],
    }


def node_retrieval(state: CopilotState) -> CopilotState:
    if state.get("error"):
        return {}
    case = state["case"]
    clf = state.get("classification", {})
    query = f"{case.get('product_family')} {case.get('description', '')} {clf.get('issue_category', '')}"
    snippets = knowledge_search(query=query, product_family=case.get("product_family"), k=4)
    ids = [s["article_id"] for s in snippets]
    return {
        "knowledge_snippets": snippets,
        "source_article_ids": ids,
        "tool_log": [f"knowledge_search tool: {len(snippets)} snippets, ids={ids}"],
    }


def node_sla(state: CopilotState) -> CopilotState:
    if state.get("error"):
        return {}
    case = state["case"]
    sla = sla_lookup(case["case_id"])
    return {"sla_result": sla, "tool_log": [f"sla tool: {sla['breach_risk']}"]}


def node_recommendation(state: CopilotState) -> CopilotState:
    if state.get("error"):
        return {}
    rec, note, _ = generate_grounded_recommendation(
        case_description=state.get("case_masked_description", ""),
        classification=state.get("classification", {}),
        snippets=state.get("knowledge_snippets", []),
        sla=state.get("sla_result"),
    )
    return {"recommendation": rec, "groundedness_note": note, "tool_log": ["recommendation: generated"]}


def node_set_route(state: CopilotState) -> CopilotState:
    if state.get("error"):
        return {"route": "error"}
    clf = state.get("classification", {})
    sla = state.get("sla_result", {})
    urgency = clf.get("urgency", "medium")
    category = clf.get("issue_category", "")
    conf = float(clf.get("confidence", 0))

    if category in ("out_of_scope", "insufficient_info", "conflicting_symptoms"):
        route = "specialist"
    elif urgency == "critical":
        route = "escalation"
    elif sla.get("breach_risk") == "breached" and urgency in ("critical", "high"):
        route = "escalation"
    elif conf < 0.72:
        route = "specialist"
    else:
        route = "standard"
    return {"route": route, "tool_log": [f"route: {route}"]}


def route_after_recommendation(state: CopilotState) -> str:
    if state.get("error"):
        return "respond_error"
    r = state.get("route", "standard")
    if r == "escalation":
        return "escalation_prep"
    if r == "specialist":
        return "specialist_review"
    return "compose_response"


def node_escalation_prep(state: CopilotState) -> CopilotState:
    case = state["case"]
    clf = state.get("classification", {})
    reason = f"Urgency {clf.get('urgency')}; category {clf.get('issue_category')}"
    proposal = prepare_escalation(case_id=case["case_id"], reason=reason)
    return {
        "escalation_proposal": proposal,
        "approval_action": "escalation",
        "awaiting_human": True,
        "tool_log": ["escalation tool: draft prepared (pending approval)"],
    }


def node_specialist_review(state: CopilotState) -> CopilotState:
    case = state["case"]
    clf = state.get("classification", {})
    if clf.get("issue_category") == "out_of_scope":
        return {
            "final_response": (
                "This request appears outside supported product scope. "
                "Provide a polite limitation response and clarify which product family applies."
            ),
            "awaiting_human": False,
            "approval_action": "none",
            "tool_log": ["specialist: out_of_scope safe response"],
        }
    proposal = prepare_escalation(
        case_id=case["case_id"],
        reason="Specialist queue: complex or insufficient evidence",
        proposed_tier="Tier 2 Specialist",
    )
    return {
        "escalation_proposal": proposal,
        "approval_action": "escalation",
        "awaiting_human": True,
        "tool_log": ["specialist: escalation draft for review"],
    }


def node_compose_response(state: CopilotState) -> CopilotState:
    if state.get("final_response"):
        return {}
    cites = state.get("source_article_ids") or []
    cite_str = ", ".join(f"[{c}]" for c in sorted(set(cites))) if cites else "no KB citations"
    body = state.get("recommendation", "")
    sla = state.get("sla_result", {})
    response = (
        f"=== CX Copilot Response (simulated) ===\n"
        f"Knowledge sources: {cite_str}\n"
        f"SLA breach risk: {sla.get('breach_risk', 'n/a')}\n\n"
        f"{body}\n\n"
        f"Groundedness: {state.get('groundedness_note', '')}"
    )
    return {"final_response": response, "awaiting_human": False}


def node_case_update_prep(state: CopilotState) -> CopilotState:
    """Standard path: propose CRM status change (requires approval)."""
    case = state["case"]
    if str(case.get("status", "")).lower() == "closed":
        return {"approval_action": "none", "tool_log": ["case_update: skipped (closed)"]}
    proposal = prepare_case_update(case["case_id"], "In Progress")
    return {
        "case_update_proposal": proposal,
        "approval_action": "case_update",
        "awaiting_human": True,
        "tool_log": ["case_update: draft status In Progress (pending approval)"],
    }


def route_after_compose(state: CopilotState) -> str:
    return "case_update"


def route_after_case_update_prep(state: CopilotState) -> str:
    if state.get("approval_action") == "none":
        return "done"
    return "approval"


def node_human_approval_gate(state: CopilotState) -> CopilotState:
    approval = state.get("approval") or {}
    decision = approval.get("decision")
    action = state.get("approval_action", "escalation")
    note = approval.get("reviewer_note", "")

    if decision == "approved" and action == "escalation":
        proposal = {**(state.get("escalation_proposal") or {}), "status": "approved"}
        return {
            "escalation_proposal": proposal,
            "awaiting_human": False,
            "approval": {**approval, "consequential_action": "escalation_submit"},
            "tool_log": [f"approval: APPROVED escalation ({note})"],
        }
    if decision == "rejected" and action == "escalation":
        proposal = {**(state.get("escalation_proposal") or {}), "status": "rejected"}
        return {
            "escalation_proposal": proposal,
            "awaiting_human": False,
            "final_response": (
                "Escalation was rejected by reviewer. Continue standard troubleshooting "
                "per recommendation and document reviewer note."
            ),
            "tool_log": ["approval: REJECTED escalation"],
        }
    if decision == "need_more_info" and action == "escalation":
        proposal = {**(state.get("escalation_proposal") or {}), "status": "pending_info"}
        return {
            "escalation_proposal": proposal,
            "awaiting_human": False,
            "final_response": (
                "Reviewer requested more information before escalation. "
                "Send customer clarification questionnaire and re-run workflow."
            ),
            "tool_log": ["approval: NEED_MORE_INFO"],
        }

    if decision == "approved" and action == "case_update":
        prop = state.get("case_update_proposal") or {}
        prop = {**prop, "status": "approved"}
        result = apply_approved_case_update(prop["case_id"], prop["proposed_status"])
        body = state.get("final_response", "")
        extra = (
            f"\n\n=== Case update APPROVED (simulated) ===\n"
            f"{result['previous_status']} → {result['new_status']}\n{result['message']}"
        )
        return {
            "case_update_proposal": prop,
            "case_update_result": result,
            "final_response": body + extra,
            "awaiting_human": False,
            "tool_log": ["approval: APPROVED case update"],
        }
    if decision == "rejected" and action == "case_update":
        prop = {**(state.get("case_update_proposal") or {}), "status": "rejected"}
        return {
            "case_update_proposal": prop,
            "awaiting_human": False,
            "final_response": (state.get("final_response") or "")
            + "\n\nCase status change was rejected; no CRM update applied (simulated).",
            "tool_log": ["approval: REJECTED case update"],
        }
    if decision == "need_more_info" and action == "case_update":
        prop = {**(state.get("case_update_proposal") or {}), "status": "pending_info"}
        return {
            "case_update_proposal": prop,
            "awaiting_human": False,
            "final_response": (state.get("final_response") or "")
            + "\n\nReviewer needs more info before case status update.",
            "tool_log": ["approval: NEED_MORE_INFO case update"],
        }

    return {"awaiting_human": True, "tool_log": ["approval: awaiting human decision"]}


def route_after_specialist(state: CopilotState) -> str:
    if state.get("final_response"):
        return "done"
    return "approval"


def node_post_approval_response(state: CopilotState) -> CopilotState:
    if state.get("final_response") and state.get("approval_action") != "escalation":
        return {}
    proposal = state.get("escalation_proposal", {})
    if proposal.get("status") != "approved":
        return {}
    case = state["case"]
    update = apply_approved_case_update(case["case_id"], "Escalated")
    cites = state.get("source_article_ids") or []
    cite_str = ", ".join(f"[{c}]" for c in sorted(set(cites))) if cites else "no KB citations"
    text = (
        f"=== Escalation APPROVED (simulated — not executed in production) ===\n"
        f"Proposal tier: {proposal.get('proposed_tier')}\n"
        f"Reason: {proposal.get('reason')}\n"
        f"Manager summary: {proposal.get('summary_for_manager')}\n"
        f"KB references: {cite_str}\n"
        f"Simulated case status: {update['previous_status']} → {update['new_status']}\n\n"
        f"Troubleshooting already attempted:\n{state.get('recommendation', '')}"
    )
    return {
        "final_response": text,
        "case_update_result": update,
        "awaiting_human": False,
    }


def node_respond_error(state: CopilotState) -> CopilotState:
    return {
        "final_response": f"Workflow error: {state.get('error', 'unknown')}",
        "awaiting_human": False,
    }


def build_graph(checkpointer=None):
    g = StateGraph(CopilotState)
    g.add_node("intake", node_intake)
    g.add_node("classification", node_classification)
    g.add_node("retrieval", node_retrieval)
    g.add_node("sla", node_sla)
    g.add_node("recommendation", node_recommendation)
    g.add_node("set_route", node_set_route)
    g.add_node("escalation_prep", node_escalation_prep)
    g.add_node("specialist_review", node_specialist_review)
    g.add_node("human_approval", node_human_approval_gate)
    g.add_node("compose_response", node_compose_response)
    g.add_node("case_update_prep", node_case_update_prep)
    g.add_node("post_approval_response", node_post_approval_response)
    g.add_node("respond_error", node_respond_error)

    g.set_entry_point("intake")
    g.add_edge("intake", "classification")
    g.add_edge("classification", "retrieval")
    g.add_edge("retrieval", "sla")
    g.add_edge("sla", "recommendation")
    g.add_edge("recommendation", "set_route")
    g.add_conditional_edges(
        "set_route",
        route_after_recommendation,
        {
            "escalation_prep": "escalation_prep",
            "specialist_review": "specialist_review",
            "compose_response": "compose_response",
            "respond_error": "respond_error",
        },
    )
    g.add_edge("escalation_prep", "human_approval")
    g.add_conditional_edges(
        "specialist_review",
        route_after_specialist,
        {"done": END, "approval": "human_approval"},
    )
    def route_after_human_approval(state: CopilotState) -> str:
        if not (state.get("approval") or {}).get("decision"):
            return "wait"
        if state.get("approval_action") == "escalation":
            return "post_escalation"
        return "end"

    g.add_conditional_edges(
        "human_approval",
        route_after_human_approval,
        {"post_escalation": "post_approval_response", "end": END, "wait": END},
    )
    g.add_edge("post_approval_response", END)
    g.add_conditional_edges("compose_response", route_after_compose, {"case_update": "case_update_prep"})
    g.add_conditional_edges(
        "case_update_prep",
        route_after_case_update_prep,
        {"done": END, "approval": "human_approval"},
    )
    g.add_edge("respond_error", END)

    memory = checkpointer or MemorySaver()
    return g.compile(
        checkpointer=memory,
        interrupt_before=["human_approval"],
    )


def get_mermaid_diagram() -> str:
    path = ROOT / "docs" / "workflow.mmd"
    return path.read_text(encoding="utf-8") if path.exists() else "See docs/workflow.mmd"