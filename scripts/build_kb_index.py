"""Build KB index: portable JSON embeddings + optional ChromaDB collection."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.kb_index import build_json_index, load_kb_documents
from src.rag import CHROMA_DIR, COLLECTION_NAME, get_embeddings, use_chroma


def main() -> None:
    emb = get_embeddings()
    n = build_json_index(emb)
    print(f"Wrote {n} embedded chunks to data/kb_chunks.json")

    if use_chroma():
        from langchain_chroma import Chroma

        documents = load_kb_documents()
        if CHROMA_DIR.exists():
            import shutil
            import time

            for attempt in range(3):
                try:
                    shutil.rmtree(CHROMA_DIR)
                    break
                except PermissionError:
                    if attempt == 2:
                        raise
                    time.sleep(1.5)
        Chroma.from_documents(
            documents=documents,
            embedding=emb,
            collection_name=COLLECTION_NAME,
            persist_directory=str(CHROMA_DIR),
        )
        print(f"Indexed {len(documents)} chunks into Chroma at {CHROMA_DIR}")
    else:
        print("Chroma skipped (default). Set USE_CHROMA=1 to also build chroma_db/.")


if __name__ == "__main__":
    main()