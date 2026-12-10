# CX Support Copilot (Capstone Prototype)

Agentic copilot for CX support teams: **classification**, **RAG** over a fictional knowledge base, **simulated tools** (case lookup, SLA, escalation draft), **conditional routing**, and **human-in-the-loop** approval with LangGraph checkpointing.

> Training prototype only — synthetic cases, local ChromaDB, mocked tools. No production CRM or network systems.

## Quick start

```powershell
cd "c:\Users\Admin\Desktop\CAPSTONE PROJECT"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Optional: set OPENAI_API_KEY for live embeddings + LLM answers
python scripts\build_kb_index.py
# Creates data/kb_chunks.json (default retrieval). Optional: set USE_CHROMA=1 for chroma_db/.
```

### Web UI (interactive testing)

```powershell
streamlit run app.py
```

Opens **http://localhost:8501** — pick a case, run the workflow, approve/reject when paused.

### Demo a case (standard path)

```powershell
python run_demo.py --case-id CASE-1004
```

### Demo high-severity + approval pause/resume

```powershell
python run_demo.py --case-id CASE-1001
# Note the Thread ID, then:
python run_demo.py --case-id CASE-1001 --thread-id <THREAD_ID> --approval "{\"decision\":\"approved\"}"
```

Other decisions: `"rejected"`, `"need_more_info"`.

### Workflow diagram

```powershell
python run_demo.py --mermaid
```

### Batch evaluation (18 synthetic cases)

```powershell
python -m src.evaluation
```

Results append to `evaluation/evaluation_sheet.csv`. Expected outcomes reference: `evaluation/test_expectations.csv`.

## Project layout

| Path | Description |
|------|-------------|
| `data/cases.csv` | 18 synthetic CX cases |
| `data/kb/` | Fictional troubleshooting articles (IDs KB-001–KB-008) |
| `scripts/build_kb_index.py` | Chunk + embed into ChromaDB (`chroma_db/`) |
| `src/state.py` | Typed graph state (Pydantic models) |
| `src/tools.py` | Case lookup, SLA, escalation **draft** |
| `src/rag.py` | Retrieval + grounded recommendation |
| `src/graph.py` | LangGraph nodes, conditional edges, HITL interrupt |
| `run_demo.py` | CLI demo with checkpoint resume |
| `notebooks/demo.ipynb` | End-to-end walkthrough |
| `docs/ARCHITECTURE.md` | Architecture and governance notes |

## Acceptance criteria mapping

| Criterion | How it is demonstrated |
|-----------|-------------------------|
| ≥15 cases end-to-end | `data/cases.csv` (18) + `src.evaluation` → `evaluation_report.md` |
| Case update before CRM write | Standard path → `case_update_prep` → HITL → `apply_approved_case_update` |
| Knowledge search tool | `knowledge_search` in `src/tools.py`, used in retrieval node |
| LLM classification (optional) | `src/classification.py` when `OPENAI_API_KEY` is set |
| KB article IDs in recommendations | `source_article_ids` in state; cited in `final_response` |
| High-severity → escalation approval | Routes `escalation` for sev-1 / critical / SLA breach |
| No completion before approval | `prepare_escalation` status `draft`; interrupt before `human_approval` |
| Pause/resume | `MemorySaver` + `--thread-id` + `--approval` |
| Unsupported / weak evidence | CASE-1006 out-of-scope; offline abstention without retrieval |

## Modes

- **With `OPENAI_API_KEY`**: OpenAI embeddings + chat for classification-quality recommendations grounded on retrieved chunks.
- **Without API key**: `FakeEmbeddings` + rule-based classification and safe templated responses (fully runnable offline after indexing).

## Limitations

- Classification is rule-based (extensible to LLM).
- SLA elapsed time uses wall-clock vs synthetic `created_at` (adjust reference time in tests if needed).
- Escalation and case updates are **simulated** JSON payloads only.

## Presentation outline

1. Business problem (inconsistent triage, slow KB search)
2. Architecture (`docs/ARCHITECTURE.md`, live `run_demo.py`)
3. Synthetic data + privacy/masking
4. Live demo: standard case, escalation approval, rejection path
5. Evaluation sheet + known limitations
6. Governance: abstention, approval gates, no production connectors
7. Production next steps: observability, RBAC, real ticket APIs, eval harness in CI

## Team notes (3–5 people)

- **Data/KB**: cases.csv, articles, index script  
- **RAG/Prompts**: `src/rag.py`, grounding prompts  
- **Orchestration**: `src/graph.py`, routing, HITL  
- **Demo/QA**: notebook, evaluation, presentation  