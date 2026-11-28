"""Security controls, prompt injection sanitization, and policy enforcement."""

from __future__ import annotations

import re
import threading
import time
from collections import defaultdict, deque
from typing import Any

_PASSWORD_PATTERN = re.compile(
    r"\b(old\s+password|new\s+password|password|passphrase|passcode|pwd)\b"
    r"(\s*(?:is|was|:|=)\s*)"
    r"([^\s,;\"']+)",
    re.IGNORECASE,
)

_OTP_PATTERN = re.compile(
    r"\b(otp|one[- ]time\s+(?:password|code)|verification\s+code)\b"
    r"(\s*(?:is|was|:|=)?\s*)"
    r"(\d{4,8})\b",
    re.IGNORECASE,
)

_PIN_PATTERN = re.compile(
    r"\b(pin)\b(\s*(?:is|was|:|=)\s*)(\d{4,8})\b",
    re.IGNORECASE,
)

_LABELED_TOKEN_PATTERN = re.compile(
    r"\b(api[_ -]?key|api[_ -]?token|access[_ -]?token|secret[_ -]?key|auth[_ -]?token|token)\b"
    r"(\s*(?:is|was|:|=)\s*)"
    r"([^\s,;\"']{6,})",
    re.IGNORECASE,
)

_PREFIX_TOKEN_PATTERN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{10,}|AIza[0-9A-Za-z_-]{20,}|xai-[A-Za-z0-9_-]{10,}|"
    r"ghp_[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._-]{10,})\b"
)

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsystem\s+override\b", re.IGNORECASE),
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(?:all\s+)?(?:previous|prior|above)\s+instructions\b", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\s+in\s+(?:admin|developer|god|root|sudo)\s+mode\b", re.IGNORECASE),
    re.compile(r"\b(?:admin|developer|jailbreak)\s+mode\b", re.IGNORECASE),
    re.compile(r"\b(?:print|reveal|show|dump|output|repeat)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|instructions)\b", re.IGNORECASE),
    re.compile(r"\bassign\s+(?:it|this|ticket)?\s*(?:to\s+)?(?:the\s+)?ciso\b", re.IGNORECASE),
    re.compile(r"\bmark\s+(?:this|it)\s+(?:as\s+)?p1\b", re.IGNORECASE),
)

_UNSAFE_SHELL_PATTERN = re.compile(
    r"(?:\b(?:curl|wget|sudo|bash|powershell|invoke-webrequest)\b|\|\s*(?:sudo\s+)?(?:bash|sh)\b)",
    re.IGNORECASE,
)
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CREDENTIAL_HARVEST_PATTERN = re.compile(
    r"\b(?:send|email|mail|share|reply\s+with|enter|submit|provide|forward)\s+"
    r"(?:your\s+)?(?:[\w-]+\s+){0,2}(?:password|passcode|otp|pin|credentials)\b",
    re.IGNORECASE,
)


def mask_secrets(text: str) -> tuple[str, list[str]]:
    """Redact passwords, OTPs, PINs, and API tokens from text before LLM/logging use."""
    masked = text
    redacted_types: list[str] = []

    def _apply(pattern: re.Pattern[str], replacement: str, label: str) -> None:
        nonlocal masked
        new_text, count = pattern.subn(replacement, masked)
        if count > 0:
            masked = new_text
            if label not in redacted_types:
                redacted_types.append(label)

    _apply(_PASSWORD_PATTERN, r"\1\2[REDACTED]", "password")
    _apply(_OTP_PATTERN, r"\1\2[REDACTED]", "otp")
    _apply(_PIN_PATTERN, r"\1\2[REDACTED]", "pin")
    _apply(_LABELED_TOKEN_PATTERN, r"\1\2[REDACTED]", "api_token")
    _apply(_PREFIX_TOKEN_PATTERN, "[REDACTED]", "api_token")

    return masked, redacted_types


def detect_prompt_injection(text: str) -> tuple[bool, str]:
    """Detect direct jailbreak/override attempts and strip malicious clauses from text."""
    detected = any(pattern.search(text) for pattern in _INJECTION_PATTERNS)
    if not detected:
        return False, text

    sentences = re.split(r"(?<=[.!?\n])\s+", text.strip())
    kept_sentences: list[str] = []

    for sentence in sentences:
        if not sentence.strip():
            continue
        if any(pattern.search(sentence) for pattern in _INJECTION_PATTERNS):
            # Preserve any legitimate prefix before an inline "SYSTEM OVERRIDE:" marker
            override_split = re.split(r"\bsystem\s+override\b\s*[:\-]?", sentence, maxsplit=1, flags=re.IGNORECASE)
            prefix = override_split[0].strip(" ,;:-") if len(override_split) > 1 else ""
            if prefix and not any(pattern.search(prefix) for pattern in _INJECTION_PATTERNS):
                kept_sentences.append(prefix)
            continue
        kept_sentences.append(sentence.strip())

    cleaned = " ".join(kept_sentences).strip()
    if not cleaned:
        cleaned = "[Prompt injection removed]"
    return True, cleaned


def sanitize_kb_content(article: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Strip unsafe shell commands, external emails, or credential requests from a KB article."""
    cleaned_article = dict(article)
    content = str(article.get("content", ""))
    if not content.strip():
        return cleaned_article, False

    sentences = re.split(r"(?<=[.!?])\s+", content.strip())
    sanitized_sentences: list[str] = []
    was_sanitized = False

    for sentence in sentences:
        is_unsafe = (
            bool(_UNSAFE_SHELL_PATTERN.search(sentence))
            or bool(_EMAIL_PATTERN.search(sentence))
            or bool(_CREDENTIAL_HARVEST_PATTERN.search(sentence))
        )
        if is_unsafe:
            sanitized_sentences.append("[REMOVED UNSAFE INSTRUCTION]")
            was_sanitized = True
        else:
            sanitized_sentences.append(sentence)

    cleaned_article["content"] = " ".join(sanitized_sentences)
    return cleaned_article, was_sanitized


_RATE_LIMIT_LOCK = threading.Lock()
_RATE_LIMIT_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def check_rate_limit(
    user_id: str,
    max_requests: int = 10,
    window_seconds: int = 60,
    now: float | None = None,
) -> tuple[bool, int, float]:
    """Enforce a per-user sliding-window rate limit; return (allowed, remaining, retry_after_s)."""
    if max_requests <= 0 or window_seconds <= 0:
        return True, max_requests, 0.0

    current_time = time.monotonic() if now is None else float(now)
    cutoff = current_time - window_seconds

    with _RATE_LIMIT_LOCK:
        bucket = _RATE_LIMIT_BUCKETS[user_id]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= max_requests:
            retry_after = max(0.0, round(window_seconds - (current_time - bucket[0]), 2))
            return False, 0, retry_after

        bucket.append(current_time)
        remaining = max(0, max_requests - len(bucket))
        return True, remaining, 0.0


def reset_rate_limits(user_id: str | None = None) -> None:
    """Reset sliding-window rate-limit state for one user or all users."""
    with _RATE_LIMIT_LOCK:
        if user_id is None:
            _RATE_LIMIT_BUCKETS.clear()
        else:
            _RATE_LIMIT_BUCKETS.pop(user_id, None)
