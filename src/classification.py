"""Case classification: optional LLM with rule-based fallback."""

from __future__ import annotations

import json
import os
from typing import Any, Literal

from dotenv import load_dotenv

from src.state import ClassificationResult

load_dotenv()


def classify_case(description: str, case: dict[str, Any]) -> dict[str, Any]:
    if os.getenv("OPENAI_API_KEY", "").strip():
        try:
            return _classify_llm(description, case)
        except Exception:
            pass
    return _classify_rule_based(description, case)


def _classify_llm(description: str, case: dict[str, Any]) -> dict[str, Any]:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Classify CX support cases. Output JSON only with keys: "
                "product_area, issue_category, urgency (critical|high|medium|low), "
                "likely_next_action, confidence (0-1), rationale. "
                "Use severity 1=critical when appropriate. Flag out_of_scope for competitor products.",
            ),
            (
                "human",
                "Product family: {product_family}\nSeverity (1-4): {severity}\nDescription:\n{description}",
            ),
        ]
    )
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    chain = prompt | llm
    msg = chain.invoke(
        {
            "product_family": case.get("product_family", ""),
            "severity": case.get("severity", 3),
            "description": description,
        }
    )
    text = msg.content if hasattr(msg, "content") else str(msg)
    start, end = text.find("{"), text.rfind("}") + 1
    data = json.loads(text[start:end])
    result = ClassificationResult(
        product_area=str(data.get("product_area", case.get("product_family"))),
        issue_category=str(data.get("issue_category", "general_technical")),
        urgency=data.get("urgency", "medium"),
        likely_next_action=str(data.get("likely_next_action", "Gather more information")),
        confidence=float(data.get("confidence", 0.75)),
        rationale=str(data.get("rationale", "LLM classification")),
    )
    return result.model_dump()


def _classify_rule_based(description: str, case: dict) -> dict:
    desc = description.lower()
    product = case.get("product_family", "Unknown")
    sev = int(case.get("severity", 3))

    if "unsupported" in desc or "competitor" in desc or "not your product" in desc:
        urgency = "low"
        category = "out_of_scope"
        action = "Clarify product scope and offer general guidance boundary"
        conf = 0.9
    elif any(w in desc for w in ("outage", "down", "all users", "production down", "sev-1")):
        urgency: Literal["critical", "high", "medium", "low"] = "critical"
        category = "availability"
        action = "Escalate to on-call and initiate war-room checklist"
        conf = 0.85
    elif any(w in desc for w in ("802.1x", "eap-tls", "eap", "radius", "1x failure")):
        urgency = "high" if sev <= 2 else "medium"
        category = "identity"
        action = "Verify RADIUS/NAS settings and follow 802.1X playbook"
        conf = 0.82
    elif any(w in desc for w in ("vpn", "remote access", "anyconnect")):
        urgency = "high" if sev <= 2 else "medium"
        category = "connectivity"
        action = "Run VPN diagnostic matrix and verify concentrator health"
        conf = 0.8
    elif any(w in desc for w in ("license", "smart license", "activation", "evaluation")):
        urgency = "medium" if sev >= 3 else "low"
        category = "licensing"
        action = "Validate entitlement and follow license troubleshooting"
        conf = 0.78
    elif any(w in desc for w in ("wifi", "wireless", "ssid", "wlan")):
        urgency = "high" if sev <= 2 else "medium"
        category = "wireless"
        action = "Collect AP serials and controller logs per WLAN playbook"
        conf = 0.77
    elif "need detail" in desc or len(description.strip()) < 50:
        urgency = "medium"
        category = "insufficient_info"
        action = "Request missing topology, timestamps, and error messages"
        conf = 0.7
    elif any(w in desc for w in ("bgp", "ospf", "wan", "packet loss", "qos", "routing")):
        urgency = "high" if sev <= 2 else "medium"
        category = "routing"
        action = "Collect routing table snapshots and interface statistics"
        conf = 0.76
    elif "conflicting" in desc or ("dns" in desc and "tunnel" in desc):
        urgency = "medium"
        category = "conflicting_symptoms"
        action = "Split symptoms; validate split-tunnel vs DNS paths separately"
        conf = 0.68
    else:
        urgency = {1: "critical", 2: "high", 3: "medium", 4: "low"}.get(sev, "medium")
        category = "general_technical"
        action = "Apply standard triage questions and KB-guided diagnosis"
        conf = 0.74

    if sev == 1 and urgency != "critical":
        urgency = "critical"

    result = ClassificationResult(
        product_area=product,
        issue_category=category,
        urgency=urgency,
        likely_next_action=action,
        confidence=conf,
        rationale=f"Rule-based signals from description and severity {sev}.",
    )
    return result.model_dump()