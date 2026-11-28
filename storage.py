"""Conversation logging, debug logging, and persistent storage helpers."""

from __future__ import annotations

import json
import logging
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
