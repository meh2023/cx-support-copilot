"""Shared checkpointer for demo pause/resume across CLI runs."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

ROOT = Path(__file__).resolve().parent.parent
SQLITE_PATH = ROOT / "data" / "checkpoints.sqlite"


def get_checkpointer():
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver

        SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(SQLITE_PATH), check_same_thread=False)
        return SqliteSaver(conn)
    except Exception:
        return MemorySaver()