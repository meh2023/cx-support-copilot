"""RAG over fictional KB: ChromaDB (optional) or portable JSON index."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.kb_index import search_json_index
from src.state import KnowledgeSnippet

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "cx_troubleshooting_kb"


def has_openai_key() -> bool:
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


def use_chroma() -> bool:
    return os.getenv("USE_CHROMA", "0").strip() == "1"


def get_embeddings():
    if not has_openai_key():
        from langchain_community.embeddings import FakeEmbeddings

        return FakeEmbeddings(size=384)
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))


def _snippets_from_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    snippets: list[dict[str, Any]] = []
    for hit in hits:
        meta = hit.get("metadata") or {}
        snip = KnowledgeSnippet(
            article_id=str(meta.get("article_id", "UNKNOWN")),
            title=str(meta.get("title", "Untitled")),
            section=str(meta.get("section", "General")),
            content=str(hit.get("content", "")),
            score=hit.get("score"),
        )
        snippets.append(snip.model_dump())
    return snippets


def retrieve_for_case(query: str, product_family: str | None = None, k: int = 4) -> list[dict[str, Any]]:
    """Section-aware retrieval with optional product filter in metadata."""
    emb = get_embeddings()

    if not use_chroma():
        hits = search_json_index(query, emb.embed_query(query), product_family, k)
        if hits:
            return _snippets_from_hits(hits)
        return _keyword_fallback(query, product_family, k)

    try:
        from langchain_chroma import Chroma

        vs = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=emb,
            persist_directory=str(CHROMA_DIR),
        )
        filter_dict = {"product_family": product_family} if product_family else None
        if filter_dict:
            docs = vs.similarity_search(query, k=k, filter=filter_dict)
        else:
            docs = vs.similarity_search(query, k=k)
        hits = [{"content": d.page_content, "metadata": d.metadata, "score": None} for d in docs]
        return _snippets_from_hits(hits)
    except Exception:
        hits = search_json_index(query, emb.embed_query(query), product_family, k)
        if hits:
            return _snippets_from_hits(hits)
        return _keyword_fallback(query, product_family, k)


def _keyword_fallback(query: str, product_family: str | None, k: int) -> list[dict[str, Any]]:
    kb_dir = PROJECT_ROOT / "data" / "kb"
    hits: list[dict[str, Any]] = []
    q = query.lower()
    for path in sorted(kb_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        meta_line = text.split("\n")[0] if text else ""
        article_id = path.stem.upper()
        if "article_id:" in meta_line.lower():
            article_id = meta_line.split(":", 1)[1].strip()
        if product_family and product_family.lower() not in text.lower():
            continue
        if any(tok in text.lower() for tok in q.split() if len(tok) > 3):
            hits.append(
                KnowledgeSnippet(
                    article_id=article_id,
                    title=path.stem.replace("_", " ").title(),
                    section="Body",
                    content=text[:800],
                ).model_dump()
            )
    return hits[:k]


def get_llm():
    if not has_openai_key():
        return None
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0.2,
    )


def generate_grounded_recommendation(
    case_description: str,
    classification: dict[str, Any],
    snippets: list[dict[str, Any]],
    sla: dict[str, Any] | None,
) -> tuple[str, str, list[str]]:
    """
    Returns (recommendation, groundedness_note, source_article_ids).
    """
    source_ids = sorted({s["article_id"] for s in snippets})
    context_blocks = []
    for s in snippets:
        context_blocks.append(
            f"[{s['article_id']}] {s['title']} — {s['section']}\n{s['content'][:600]}"
        )
    context = "\n\n---\n\n".join(context_blocks) if context_blocks else "(No retrieved articles.)"

    if get_llm() is None:
        rec, note = _offline_recommendation(case_description, classification, snippets, sla)
        return rec, note, source_ids

    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a CX support copilot. Ground answers ONLY in the provided knowledge snippets. "
                "If evidence is insufficient, say so and ask clarifying questions. "
                "Cite article IDs in brackets like [KB-001]. Separate facts from assumptions.",
            ),
            (
                "human",
                "Case description:\n{description}\n\n"
                "Classification:\n{classification}\n\n"
                "SLA:\n{sla}\n\n"
                "Knowledge:\n{context}\n\n"
                "Provide: summary, likely root cause hypothesis, next steps, and required article citations.",
            ),
        ]
    )
    chain = prompt | get_llm()
    msg = chain.invoke(
        {
            "description": case_description,
            "classification": classification,
            "sla": sla or {},
            "context": context,
        }
    )
    text = msg.content if hasattr(msg, "content") else str(msg)
    note = "LLM generation constrained to retrieved snippets."
    if not snippets:
        note = "No retrieval hits; response should avoid speculative troubleshooting steps."
    return text, note, source_ids


def _offline_recommendation(
    case_description: str,
    classification: dict[str, Any],
    snippets: list[dict[str, Any]],
    sla: dict[str, Any] | None,
) -> tuple[str, str]:
    cites = ", ".join(f"[{s['article_id']}]" for s in snippets[:3]) or "none"
    action = classification.get("likely_next_action", "Gather more information")
    urgency = classification.get("urgency", "medium")
    sla_bit = ""
    if sla and sla.get("breach_risk") in ("warning", "breached"):
        sla_bit = f" SLA status: {sla['breach_risk']} — prioritize timely response."

    if not snippets:
        return (
            f"Insufficient knowledge evidence for a definitive procedure. "
            f"Suggested action: {action}. Urgency: {urgency}.{sla_bit} "
            "Request logs, topology, and recent change window from the customer.",
            "Abstention: no KB articles matched; rule-based safe guidance only.",
        )

    first = snippets[0]
    return (
        f"Based on retrieved articles {cites}: follow section '{first['section']}' in [{first['article_id']}] "
        f"for initial triage. Suggested action: {action}. Urgency: {urgency}.{sla_bit} "
        "Validate symptoms against the cited steps before escalating.",
        "Rule-based grounded template using top retrieval hit.",
    )