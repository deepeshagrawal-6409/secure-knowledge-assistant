"""Structured audit logging without leaking raw API keys or restricted text."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.config import get_settings


def _sanitize_query(query: Optional[str], max_len: int = 300) -> str:
    """Trim and normalize query text for safe audit logging."""
    if not query:
        return ""
    cleaned = " ".join(query.split())
    return cleaned[:max_len]


def log_audit_event(
    *,
    team: str,
    tool: str,
    query: str,
    outcome: str,
    log_path: Optional[str] = None,
) -> None:
    """Append a single audit entry as JSONL.

    Explicitly records only timestamp, team, tool, sanitized query, and outcome.
    Never logs raw API keys or restricted document content.
    """
    target = Path(log_path or get_settings().audit_log_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "team": team,
        "tool": tool,
        "query": _sanitize_query(query),
        "outcome": outcome,
    }
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
