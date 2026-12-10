"""Load KB chunks and build/query a portable embedding index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KB_DIR = PROJECT_ROOT / "data" / "kb"
CHUNKS_JSON = PROJECT_ROOT / "data" / "kb_chunks.json"
HEADERS = [("#", "section"), ("##", "section")]


def parse_front_matter(text: str) -> dict[str, str]:
    meta: dict[str, str] = {}
    for line in text.splitlines()[:12]:
        if line.lower().startswith("article_id:"):
            meta["article_id"] = line.split(":", 1)[1].strip()
        elif line.lower().startswith("title:"):
            meta["title"] = line.split(":", 1)[1].strip()
        elif line.lower().startswith("product_family:"):
            meta["product_family"] = line.split(":", 1)[1].strip()
    return meta


def load_kb_documents() -> list[Document]:
    docs: list[Document] = []
    for path in sorted(KB_DIR.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        base_meta = parse_front_matter(raw)
        if "article_id" not in base_meta:
            base_meta["article_id"] = path.stem.split("_")[0].upper()
        md_split = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS)
        sections = md_split.split_text(raw)
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
        for sec in sections:
            meta = {**base_meta, **(sec.metadata or {})}
            for chunk in splitter.split_text(sec.page_content):
                chunk = chunk.strip()
                if len(chunk) < 40:
                    continue
                docs.append(Document(page_content=chunk, metadata=meta))
    return docs


def build_json_index(embeddings_fn) -> int:
    documents = load_kb_documents()
    records: list[dict[str, Any]] = []
    for doc in documents:
        vec = embeddings_fn.embed_query(doc.page_content)
        records.append(
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "embedding": vec,
            }
        )
    CHUNKS_JSON.write_text(json.dumps(records), encoding="utf-8")
    return len(records)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def search_json_index(query: str, query_vec: list[float], product_family: str | None, k: int) -> list[dict[str, Any]]:
    if not CHUNKS_JSON.exists():
        return []
    records = json.loads(CHUNKS_JSON.read_text(encoding="utf-8"))
    scored: list[tuple[float, dict[str, Any]]] = []
    for rec in records:
        meta = rec.get("metadata") or {}
        if product_family and meta.get("product_family") != product_family:
            continue
        score = _cosine(query_vec, rec["embedding"])
        scored.append((score, rec))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [{"content": r["content"], "metadata": r["metadata"], "score": s} for s, r in scored[:k]]