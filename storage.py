"""Conversation logging and persistent storage helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
CONVERSATIONS_PATH = BASE_DIR / "conversations.jsonl"


def log_conversation(
    record: dict[str, Any],
    log_path: Path = CONVERSATIONS_PATH,
) -> None:
    """Append a single decision record as a JSON line to conversations.jsonl."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_conversations(log_path: Path = CONVERSATIONS_PATH) -> list[dict[str, Any]]:
    """Read and return all saved decision records from conversations.jsonl."""
    if not log_path.exists():
        return []

    records: list[dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    return records
