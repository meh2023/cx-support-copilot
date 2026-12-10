"""Typed LangGraph state for the CX support copilot workflow."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, Field
from typing_extensions import TypedDict

import operator


class CaseRecord(BaseModel):
    case_id: str
    customer_segment: str
    product_family: str
    severity: int = Field(ge=1, le=4, description="1=critical, 4=low")
    channel: str
    description: str
    created_at: str
    sla_target_hours: float
    status: str
    customer_name: Optional[str] = None
    contact_email: Optional[str] = None


class ClassificationResult(BaseModel):
    product_area: str
    issue_category: str
    urgency: Literal["critical", "high", "medium", "low"]
    likely_next_action: str
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


class KnowledgeSnippet(BaseModel):
    article_id: str
    title: str
    section: str
    content: str
    score: Optional[float] = None


class SLAResult(BaseModel):
    case_id: str
    sla_target_hours: float
    hours_elapsed: float
    hours_remaining: float
    breach_risk: Literal["none", "warning", "breached"]
    policy_note: str


class CaseUpdateProposal(BaseModel):
    case_id: str
    previous_status: str
    proposed_status: str
    requires_approval: bool = True
    status: Literal["draft", "approved", "rejected", "pending_info"] = "draft"


class EscalationProposal(BaseModel):
    case_id: str
    proposed_tier: str
    reason: str
    summary_for_manager: str
    requires_approval: bool = True
    status: Literal["draft", "approved", "rejected", "pending_info"] = "draft"


class ApprovalRecord(BaseModel):
    decision: Optional[Literal["approved", "rejected", "need_more_info"]] = None
    reviewer_note: str = ""
    consequential_action: str = ""


def merge_lists(left: list[Any], right: list[Any]) -> list[Any]:
    return left + right


class CopilotState(TypedDict, total=False):
    """Graph state persisted via checkpointer."""

    case: dict[str, Any]
    case_masked_description: str
    classification: dict[str, Any]
    knowledge_snippets: Annotated[list[dict[str, Any]], merge_lists]
    source_article_ids: Annotated[list[str], merge_lists]
    sla_result: dict[str, Any]
    tool_log: Annotated[list[str], merge_lists]
    recommendation: str
    groundedness_note: str
    route: str
    escalation_proposal: dict[str, Any]
    case_update_proposal: dict[str, Any]
    approval_action: str
    case_update_result: dict[str, Any]
    approval: dict[str, Any]
    final_response: str
    error: str
    awaiting_human: bool