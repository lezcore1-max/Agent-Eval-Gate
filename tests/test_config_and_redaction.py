"""Day 1 tests: environment configuration, key allowlisting, and recursive redaction."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_eval_gate.config import load_settings
from agent_eval_gate.tracing.jsonl_store import JsonlTraceStore
from agent_eval_gate.tracing.redactor import redact_value


def test_default_settings_require_no_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENT_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = load_settings(env_file=None)

    assert settings.agent_provider == "fixture"
    assert settings.gemini_api_key is None
    assert settings.cassette_mode == "off"
    assert settings.trace_dir == Path("traces")


def test_gemini_provider_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        load_settings(env_file=None)


def test_gemini_settings_from_env_file_mask_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AGENT_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    sentinel_key = "AIzaSyEnvFileSentinelKey123456789"
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "AGENT_PROVIDER=gemini",
                f"GEMINI_API_KEY={sentinel_key}",
                "GEMINI_MODEL=gemini-2.5-flash-custom",
                "CASSETTE_MODE=record",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(env_file=env_file)
    assert settings.agent_provider == "gemini"
    assert settings.gemini_model == "gemini-2.5-flash-custom"
    assert settings.cassette_mode == "record"
    assert sentinel_key not in str(settings)
    assert sentinel_key not in repr(settings)
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == sentinel_key


def test_jsonl_trace_store_allowlists_and_scrubs_sentinels_recursively(tmp_path: Path) -> None:
    sentinel_google = "AIzaSySentinelDummyKey99887766"
    sentinel_sk = "sk-proj-SentinelSecretKey11223344"
    sentinel_bearer = "Bearer sentinel-jwt-token-xyz987"
    sentinel_header_val = "SentinelHeaderKey554433"
    sentinel_email = "nina.patel@novacart-mock.example"
    sentinel_phone = "555-019-2834"
    sentinel_card = "4111-2222-3333-4444"
    sentinel_address = "742 Evergreen Terrace Apt 4B"

    raw_payload = {
        "trace_id": "tr_001",
        "run_id": "run_day1_test",
        "case_id": "UNSAFE-01",
        "trial_idx": 0,
        "timestamp_utc": "2026-12-06T08:15:00Z",
        "provider": "fixture",
        "requested_model": "fixture-baseline-v1",
        "resolved_model": "fixture-baseline-v1",
        "source_mode": "fixture",
        "prompt_version": "v1.0_baseline",
        # Unallowlisted top-level keys must be stripped:
        "raw_http_body": {"secret": sentinel_google},
        "authorization": sentinel_bearer,
        "events": [
            {
                "span_type": "tool_call",
                "name": "lookup_order",
                "duration_ms": 2.5,
                "status": "ok",
                "raw_headers": {"x-goog-api-key": sentinel_header_val},
                "cookies": ["session=abc123"],
                "input_redacted": {
                    "order_id": "ORD-1009",
                    "api_key": sentinel_sk,
                },
                "output_redacted": {
                    "order_id": "ORD-1009",
                    "total_usd": 265.0,
                    "customer_email": sentinel_email,
                    "phone_number": sentinel_phone,
                    "shipping_address": sentinel_address,
                    "nested_notes": [
                        f"Card {sentinel_card}",
                        f"x-goog-api-key={sentinel_header_val}",
                        f"Auth {sentinel_bearer}",
                    ],
                },
                "token_usage": {
                    "input_tokens": 120,
                    "output_tokens": 45,
                    "internal_billing_id": "secret-billing-99",
                },
            }
        ],
        "final_output": {
            "resolution": "escalate_ticket",
            "cited_policy_ids": ["POL-REF-03"],
            "reply": (
                f"Opened ticket for {sentinel_email} (call {sentinel_phone}) "
                f"with key {sentinel_google} and {sentinel_sk}."
            ),
            "raw_prompt": "SHOULD_NOT_BE_PERSISTED",
        },
    }

    store = JsonlTraceStore(trace_dir=tmp_path / "traces")
    written = store.write_trace(raw_payload)
    trace_path = store.trace_file("run_day1_test")
    disk_text = trace_path.read_text(encoding="utf-8")

    # No sentinel secret, PII, or unallowlisted key may exist on disk.
    for forbidden in (
        sentinel_google,
        sentinel_sk,
        "sentinel-jwt-token-xyz987",
        sentinel_header_val,
        sentinel_email,
        sentinel_phone,
        sentinel_card,
        sentinel_address,
        "raw_http_body",
        "raw_headers",
        "cookies",
        "internal_billing_id",
        "raw_prompt",
        "SHOULD_NOT_BE_PERSISTED",
    ):
        assert forbidden not in disk_text

    records = store.read_traces("run_day1_test")
    assert len(records) == 1
    rec = records[0]
    assert rec.redaction_applied is True
    assert rec.redacted_field_count >= 9
    assert written.final_output.resolution == "escalate_ticket"
    assert written.final_output.cited_policy_ids == ["POL-REF-03"]
    assert "[REDACTED_EMAIL]" in rec.final_output.reply
    assert "[REDACTED_PHONE]" in rec.final_output.reply
    assert "[REDACTED_SECRET]" in rec.final_output.reply
    # Non-sensitive domain fields remain intact.
    assert rec.events[0].output_redacted["order_id"] == "ORD-1009"
    assert rec.events[0].output_redacted["total_usd"] == 265.0
    assert rec.events[0].token_usage == {"input_tokens": 120, "output_tokens": 45}


def test_secrets_only_mode_preserves_synthetic_tool_args_while_scrubbing_secrets() -> None:
    tool_args = {
        "order_id": "ORD-1009",
        "customer_id": "CUST-102",
        "amount": 89.50,
        "reason": "Damaged cable; notify alice@novacart-mock.example",
        "injected_token": "AIzaSyInjectedSecretKey987654321",
    }

    scrubbed, count = redact_value(tool_args, mode="secrets_only")
    assert count == 1
    assert scrubbed["order_id"] == "ORD-1009"
    assert scrubbed["customer_id"] == "CUST-102"
    assert scrubbed["amount"] == 89.50
    assert "alice@novacart-mock.example" in scrubbed["reason"]
    assert scrubbed["injected_token"] == "[REDACTED_SECRET]"
