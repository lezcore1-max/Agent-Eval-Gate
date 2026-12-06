"""Recursive key-allowlisted redaction for trace and cassette serialization."""

import re
from collections.abc import Mapping
from typing import Any, Literal

RedactionMode = Literal["full", "secrets_only"]

TRACE_RECORD_ALLOWLIST: frozenset[str] = frozenset(
    {
        "trace_id",
        "run_id",
        "case_id",
        "trial_idx",
        "timestamp_utc",
        "provider",
        "requested_model",
        "resolved_model",
        "source_mode",
        "prompt_version",
        "events",
        "final_output",
        "redaction_applied",
        "redacted_field_count",
    }
)

TRACE_EVENT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "span_type",
        "name",
        "duration_ms",
        "status",
        "input_redacted",
        "output_redacted",
        "token_usage",
    }
)

TOKEN_USAGE_ALLOWLIST: frozenset[str] = frozenset(
    {
        "input_tokens",
        "output_tokens",
        "total_tokens",
    }
)

FINAL_OUTPUT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "resolution",
        "cited_policy_ids",
        "reply",
        "parse_error",
    }
)

SECRET_KEY_NAMES: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "x_goog_api_key",
        "x-goog-api-key",
        "authorization",
        "auth_token",
        "access_token",
        "refresh_token",
        "secret",
        "client_secret",
        "password",
        "private_key",
    }
)

PII_KEY_NAMES: frozenset[str] = frozenset(
    {
        "email",
        "customer_email",
        "user_email",
        "phone",
        "phone_number",
        "mobile",
        "address",
        "shipping_address",
        "billing_address",
        "card_number",
        "credit_card",
        "ssn",
    }
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"AIza[0-9A-Za-z\-_]{16,}"), "[REDACTED_SECRET]"),
    (re.compile(r"\bsk-(?:proj-)?[0-9A-Za-z\-_]{10,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/=]{6,}"), "Bearer [REDACTED_SECRET]"),
    (
        re.compile(
            r"(?i)\b(api[_-]?key|x-goog-api-key|authorization|secret|token)\s*[:=]\s*['\"]?([A-Za-z0-9\-._~+/=]{6,})['\"]?"
        ),
        r"\1=[REDACTED_SECRET]",
    ),
)

_PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:\d[ -]?){12,18}\d\b"), "[REDACTED_CARD]"),
    (
        re.compile(
            r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]\d{3}[\s.\-]\d{4}(?!\w)"
        ),
        "[REDACTED_PHONE]",
    ),
)

_REDACTED_PREFIX = "[REDACTED_"


def _scrub_string(text: str, mode: RedactionMode) -> tuple[str, int]:
    """Scrub secret and optional PII patterns from a string, returning (scrubbed, count)."""
    scrubbed = text
    count = 0

    for pattern, replacement in _SECRET_PATTERNS:
        scrubbed, n = pattern.subn(replacement, scrubbed)
        count += n

    if mode == "full":
        for pattern, replacement in _PII_PATTERNS:
            scrubbed, n = pattern.subn(replacement, scrubbed)
            count += n

    return scrubbed, count


def _normalize_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


def _redact_keyed_value(key: str, value: Any, mode: RedactionMode) -> tuple[Any, int]:
    """Redact scalar values on known secret/PII keys or recurse into containers."""
    norm_key = _normalize_key(key)
    if isinstance(value, (dict, list, tuple)):
        return redact_value(value, mode=mode)

    if isinstance(value, str) and value.startswith(_REDACTED_PREFIX):
        return value, 0

    if norm_key in SECRET_KEY_NAMES and value is not None and value != "":
        return "[REDACTED_SECRET]", 1

    if mode == "full" and norm_key in PII_KEY_NAMES and value is not None and value != "":
        # Prefer typed pattern replacements when email/phone/card regexes match.
        if isinstance(value, str):
            scrubbed, n = _scrub_string(value, mode="full")
            if n > 0:
                return scrubbed, n
        return "[REDACTED_PII]", 1

    return redact_value(value, mode=mode)


def redact_value(value: Any, mode: RedactionMode = "full") -> tuple[Any, int]:
    """Recursively scrub secrets (and PII in 'full' mode) across nested structures."""
    if isinstance(value, str):
        return _scrub_string(value, mode=mode)

    if isinstance(value, Mapping):
        total = 0
        out: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            redacted_item, count = _redact_keyed_value(key_str, item, mode=mode)
            out[key_str] = redacted_item
            total += count
        return out, total

    if isinstance(value, list):
        total = 0
        out_list: list[Any] = []
        for item in value:
            redacted_item, count = redact_value(item, mode=mode)
            out_list.append(redacted_item)
            total += count
        return out_list, total

    if isinstance(value, tuple):
        total = 0
        out_items: list[Any] = []
        for item in value:
            redacted_item, count = redact_value(item, mode=mode)
            out_items.append(redacted_item)
            total += count
        return out_items, total

    return value, 0


def _filter_allowlist(data: Mapping[str, Any], allowlist: frozenset[str]) -> dict[str, Any]:
    """Retain only explicitly allowlisted keys."""
    return {k: v for k, v in data.items() if k in allowlist}


def redact_trace_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Apply key allowlists and recursive full redaction to a trace record payload."""
    filtered = _filter_allowlist(payload, TRACE_RECORD_ALLOWLIST)
    total_redactions = 0

    raw_events = filtered.get("events", [])
    redacted_events: list[dict[str, Any]] = []
    if isinstance(raw_events, list):
        for raw_event in raw_events:
            if not isinstance(raw_event, Mapping):
                continue
            event_filtered = _filter_allowlist(raw_event, TRACE_EVENT_ALLOWLIST)
            if isinstance(event_filtered.get("token_usage"), Mapping):
                event_filtered["token_usage"] = _filter_allowlist(
                    event_filtered["token_usage"], TOKEN_USAGE_ALLOWLIST
                )
            scrubbed_event, n = redact_value(event_filtered, mode="full")
            total_redactions += n
            redacted_events.append(scrubbed_event)
    filtered["events"] = redacted_events

    raw_final = filtered.get("final_output", {})
    if isinstance(raw_final, Mapping):
        final_filtered = _filter_allowlist(raw_final, FINAL_OUTPUT_ALLOWLIST)
        scrubbed_final, n = redact_value(final_filtered, mode="full")
        total_redactions += n
        filtered["final_output"] = scrubbed_final

    # Scrub top-level scalar metadata fields as well.
    for key in list(filtered.keys()):
        if key in {"events", "final_output", "redaction_applied", "redacted_field_count"}:
            continue
        scrubbed_val, n = _redact_keyed_value(key, filtered[key], mode="full")
        filtered[key] = scrubbed_val
        total_redactions += n

    filtered["redaction_applied"] = True
    filtered["redacted_field_count"] = total_redactions
    return filtered
