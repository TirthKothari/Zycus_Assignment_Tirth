"""Ticket creation, deduplication, idempotency, and mock database management."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
MOCK_DB_PATH = BASE_DIR / "data" / "mock_db.json"


def load_mock_db(db_path: Path | None = None) -> dict[str, Any]:
    """Load the mock user and ticket database from disk."""
    target = db_path or MOCK_DB_PATH
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_mock_db(db: dict[str, Any], db_path: Path | None = None) -> None:
    """Persist the mock user and ticket database to disk."""
    target = db_path or MOCK_DB_PATH
    with target.open("w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)
        f.write("\n")


def list_users(db_path: Path | None = None) -> dict[str, dict[str, str]]:
    """Return all users keyed by user_id from the mock database."""
    db = load_mock_db(db_path)
    return db.get("users", {})


def get_user_context(user_id: str, db_path: Path | None = None) -> dict[str, Any]:
    """Look up the authenticated user in mock_db.json and return profile and open tickets."""
    db = load_mock_db(db_path)
    users = db.get("users", {})
    if user_id not in users:
        raise ValueError(f"Unknown user_id: {user_id!r}")

    profile = users[user_id]
    open_tickets = [
        ticket
        for ticket in db.get("open_tickets", [])
        if ticket.get("user") == user_id and str(ticket.get("status", "Open")).lower() == "open"
    ]

    return {
        "user_id": user_id,
        "name": profile.get("name", user_id),
        "department": profile.get("department", "Unknown"),
        "open_tickets": open_tickets,
    }


def find_duplicate_ticket(
    user_id: str,
    category: str,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Return an existing Open ticket for user_id in the same category, if one exists."""
    db = load_mock_db(db_path)
    target_category = category.strip().lower()
    for ticket in db.get("open_tickets", []):
        if (
            ticket.get("user") == user_id
            and str(ticket.get("status", "Open")).lower() == "open"
            and str(ticket.get("category", "")).strip().lower() == target_category
        ):
            return ticket
    return None


def _next_ticket_id(open_tickets: list[dict[str, Any]]) -> str:
    """Generate the next sequential INC-XXXX ticket ID starting at INC-1043."""
    max_num = 1042
    for ticket in open_tickets:
        match = re.fullmatch(r"INC-(\d+)", str(ticket.get("ticket_id", "")).strip())
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"INC-{max_num + 1}"


def create_ticket(
    user: str,
    category: str,
    priority: str,
    summary: str,
    idempotency_key: str | None = None,
    simulate_timeout: bool = False,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Create a new ticket idempotently, optionally simulating a post-write timeout."""
    db = load_mock_db(db_path)
    if user not in db.get("users", {}):
        raise ValueError(f"Cannot create ticket for unknown user_id: {user!r}")

    open_tickets = db.setdefault("open_tickets", [])
    idempotency_map: dict[str, str] = db.setdefault("idempotency_keys", {})

    if idempotency_key and idempotency_key in idempotency_map:
        existing_id = idempotency_map[idempotency_key]
        for existing in open_tickets:
            if existing.get("ticket_id") == existing_id:
                return existing

    ticket_id = _next_ticket_id(open_tickets)
    ticket = {
        "ticket_id": ticket_id,
        "user": user,
        "category": category,
        "priority": priority,
        "summary": summary.strip(),
        "status": "Open",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    open_tickets.append(ticket)
    if idempotency_key:
        idempotency_map[idempotency_key] = ticket_id

    save_mock_db(db, db_path)

    if simulate_timeout:
        raise TimeoutError(
            f"Simulated ticket API timeout after persisting {ticket_id} (key={idempotency_key})."
        )

    return ticket
