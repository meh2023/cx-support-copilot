"""PII masking for synthetic case descriptions (training prototype)."""

from __future__ import annotations

import re

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
PHONE_RE = re.compile(r"\b(?:\+?1[-.]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")


def mask_sensitive_text(text: str) -> str:
    out = EMAIL_RE.sub("[EMAIL_REDACTED]", text)
    out = PHONE_RE.sub("[PHONE_REDACTED]", out)
    return out