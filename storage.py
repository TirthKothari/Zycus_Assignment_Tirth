"""Conversation logging, debug logging, override audit trail, and storage helpers."""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
CONVERSATIONS_PATH = BASE_DIR / "conversations.jsonl"
APP_LOG_PATH = BASE_DIR / "app.log"


def configure_logging(log_path: Path = APP_LOG_PATH) -> logging.Logger:
    """Configure and return the shared application logger without duplicate handlers."""
    logger = logging.getLogger("helpdesk")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    return logger


def read_app_logs(max_lines: int = 200, log_path: Path = APP_LOG_PATH) -> str:
    """Return the most recent lines from app.log for in-app debugging."""
    if not log_path.exists():
        return ""
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def clear_app_logs(log_path: Path = APP_LOG_PATH) -> None:
    """Truncate app.log safely even when a file handler is active."""
    if log_path.exists():
        log_path.write_text("", encoding="utf-8")


def _next_conv_id(records: list[dict[str, Any]]) -> str:
    """Generate the next sequential CONV-XXX conversation ID starting at CONV-001."""
    max_num = 0
    for record in records:
        match = re.fullmatch(r"CONV-(\d+)", str(record.get("conv_id", "")).strip())
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"CONV-{max_num + 1:03d}"


def _write_conversations_atomically(
    records: list[dict[str, Any]],
    log_path: Path = CONVERSATIONS_PATH,
) -> None:
    """Safely rewrite conversations.jsonl via a temporary file and atomic replace."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = log_path.with_name(f"{log_path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(tmp_path, log_path)


def log_conversation(
    record: dict[str, Any],
    log_path: Path = CONVERSATIONS_PATH,
) -> dict[str, Any]:
    """Assign conv_id/audit defaults and append a decision record to conversations.jsonl."""
    existing = load_conversations(log_path)
    if not record.get("conv_id"):
        record["conv_id"] = _next_conv_id(existing)
    record.setdefault("overridden", False)
    record.setdefault("audit_trail", [])

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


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


def override_decision(
    conv_id: str,
    new_category: str,
    new_priority: str,
    new_outcome: str,
    reason: str,
    agent_name: str,
    log_path: Path = CONVERSATIONS_PATH,
) -> dict[str, Any]:
    """Update a logged decision's classification/outcome and append an audit trail entry."""
    cleaned_reason = reason.strip()
    if not cleaned_reason:
        raise ValueError("Override reason is required.")

    cleaned_agent = agent_name.strip() or "helpdesk.lead"
    records = load_conversations(log_path)

    target_idx: int | None = None
    for idx, record in enumerate(records):
        if record.get("conv_id") == conv_id:
            target_idx = idx
            break

    if target_idx is None:
        raise ValueError(f"Conversation {conv_id!r} not found.")

    target = records[target_idx]
    changes: dict[str, dict[str, Any]] = {}
    for field, new_val in (
        ("category", new_category),
        ("priority", new_priority),
        ("outcome", new_outcome),
    ):
        old_val = target.get(field)
        if old_val != new_val:
            changes[field] = {"old": old_val, "new": new_val}

    audit_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "agent_name": cleaned_agent,
        "reason": cleaned_reason,
        "changes": changes,
    }

    target["category"] = new_category
    target["priority"] = new_priority
    target["outcome"] = new_outcome
    target["overridden"] = True
    target.setdefault("audit_trail", []).append(audit_entry)

    _write_conversations_atomically(records, log_path)
    return target
