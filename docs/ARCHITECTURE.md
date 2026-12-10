# Architecture

## Flow

```
Case input → masking → intake → classification → RAG retrieval → SLA tool
  → recommendation → conditional route → [standard response | specialist | escalation draft]
  → human approval (interrupt) → simulated response / escalation summary
```

## State (high level)

| Field | Purpose |
|-------|---------|
| `case` | Synthetic case record from CSV |
| `classification` | Product area, category, urgency, confidence |
| `knowledge_snippets` | Retrieved KB chunks with article IDs |
| `sla_result` | Breach risk from mocked SLA tool |
| `recommendation` | Grounded guidance text |
| `route` | `standard` \| `specialist` \| `escalation` |
| `escalation_proposal` | Draft only until approval |
| `approval` | Human decision on resume |
| `final_response` | Customer-facing simulated output |

## Tools (simulated)

| Tool | Role |
|------|------|
| `case_lookup` | Load synthetic case |
| `sla_lookup` | SLA breach risk |
| `knowledge_search` | RAG retrieval with article IDs |
| `prepare_escalation` | Draft escalation (not submitted) |
| `prepare_case_update` | Draft status change (not written) |

Standard route: **compose response → case update draft → human approval → simulated CRM write**.

## Responsible AI controls

- Recommendations cite KB `article_id` when retrieval succeeds.
- Weak retrieval triggers abstention language (offline mode enforces this).
- No case mutation or escalation completion without `approval.decision == approved`.
- Synthetic data only; PII-like fields masked in prompts.

## Diagram

See `run_demo.py --mermaid` or the LangGraph compiled graph in `src/graph.py`.