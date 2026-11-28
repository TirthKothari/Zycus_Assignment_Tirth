"""File-backed response cache with TTL, hit tracking, and Redis-swappable interface."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
CACHE_PATH = BASE_DIR / "cache.json"
CONFIG_PATH = BASE_DIR / "config.json"


def _load_cache_config(config_path: Path | None = None) -> tuple[int, float]:
    """Read cache_ttl_seconds and confidence_threshold from config.json."""
    target = config_path or CONFIG_PATH
    if not target.exists():
        return 3600, 0.7
    with target.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    ttl = int(cfg.get("cache_ttl_seconds", 3600))
    threshold = float(cfg.get("confidence_threshold", 0.7))
    return ttl, threshold


def _load_cache_store(cache_path: Path | None = None) -> dict[str, Any]:
    """Load the JSON cache store from disk."""
    target = cache_path or CACHE_PATH
    if not target.exists():
        return {}
    try:
        with target.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _save_cache_store(store: dict[str, Any], cache_path: Path | None = None) -> None:
    """Atomically persist the cache store to cache.json."""
    target = cache_path or CACHE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(store, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp_path, target)


def normalize_query(text: str) -> str:
    """Lowercase text, strip punctuation, and collapse whitespace into a canonical key."""
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(cleaned.split())


def get_cached_response(
    masked_query: str,
    cache_path: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any] | None:
    """Return a non-expired cached decision record for masked_query and increment hit_count."""
    key = normalize_query(masked_query)
    if not key:
        return None

    store = _load_cache_store(cache_path)
    entry = store.get(key)
    if not isinstance(entry, dict):
        return None

    ttl_seconds, _ = _load_cache_config(config_path)
    now = time.time()
    created_at = float(entry.get("created_at", 0))
    expires_at = float(entry.get("expires_at", created_at + ttl_seconds))

    if now > expires_at or (now - created_at) > ttl_seconds:
        store.pop(key, None)
        _save_cache_store(store, cache_path)
        return None

    entry["hit_count"] = int(entry.get("hit_count", 0)) + 1
    _save_cache_store(store, cache_path)

    cached_record = dict(entry.get("decision_record", {}))
    cached_record["cache_hit"] = True
    return cached_record


def set_cached_response(
    masked_query: str,
    decision_record: dict[str, Any],
    ttl_seconds: int = 3600,
    cache_path: Path | None = None,
    config_path: Path | None = None,
) -> bool:
    """Store a safe Answered decision record in cache.json; return True if cached."""
    default_ttl, confidence_threshold = _load_cache_config(config_path)
    effective_ttl = int(ttl_seconds if ttl_seconds is not None else default_ttl)

    # Strict safety guardrails: never cache tickets, refusals, secrets, injections, fallbacks, or low-confidence replies
    if decision_record.get("outcome") != "Answered":
        return False
    if decision_record.get("secrets_masked"):
        return False
    if decision_record.get("injection_detected"):
        return False
    if decision_record.get("fallback_used"):
        return False
    if float(decision_record.get("confidence", 0.0)) < confidence_threshold:
        return False

    key = normalize_query(masked_query)
    if not key:
        return False

    now = time.time()
    cacheable_record = {
        "category": decision_record.get("category"),
        "priority": decision_record.get("priority"),
        "in_scope": decision_record.get("in_scope", True),
        "outcome": "Answered",
        "cited_kb_id": decision_record.get("cited_kb_id"),
        "confidence": decision_record.get("confidence"),
        "response": decision_record.get("response", ""),
        "reasoning": decision_record.get("reasoning", ""),
        "kb_sanitized": bool(decision_record.get("kb_sanitized", False)),
        "llm_provider": decision_record.get("llm_provider", "cache"),
        "llm_model": decision_record.get("llm_model", "cache"),
    }

    store = _load_cache_store(cache_path)
    store[key] = {
        "created_at": now,
        "expires_at": now + effective_ttl,
        "hit_count": 0,
        "decision_record": cacheable_record,
    }
    _save_cache_store(store, cache_path)
    return True


def clear_cache(cache_path: Path | None = None) -> None:
    """Clear all cached entries in cache.json."""
    _save_cache_store({}, cache_path)


def get_cache_stats(cache_path: Path | None = None) -> dict[str, int]:
    """Return active entry count and cumulative hit count for dashboard observability."""
    store = _load_cache_store(cache_path)
    total_hits = sum(int(v.get("hit_count", 0)) for v in store.values() if isinstance(v, dict))
    return {"entries": len(store), "total_hits": total_hits}
