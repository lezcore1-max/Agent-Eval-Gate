"""Normalized LLM types, protocol, and canonical redacted request hashing."""

import hashlib
import json
from collections.abc import Sequence
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from agent_eval_gate.tracing.redactor import redact_value

SourceMode = Literal["fixture", "replay", "live"]


class ToolCallRequest(BaseModel):
    """Normalized tool invocation emitted by an LLM adapter."""

    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    thought_signature: str | None = None


class ChatMessage(BaseModel):
    """Normalized conversation turn passed to LLM providers."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    tool_name: str | None = None
    tool_call_id: str | None = None


class TokenUsage(BaseModel):
    """Token consumption summary for a single LLM call or run."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class LLMRequestParams(BaseModel):
    """Deterministic subset of generation parameters hashed into cassette manifests."""

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, ge=1)
    response_format: str = "json_prompted"


class LLMResponse(BaseModel):
    """Normalized LLM turn response including resolved model metadata."""

    requested_model: str
    resolved_model: str
    sdk_version: str
    source_mode: SourceMode
    final_text: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)


class LLMClient(Protocol):
    """Protocol satisfied by FixtureLLM, GeminiAdapter, and CassetteLLM."""

    provider_name: str
    requested_model: str

    def generate(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[dict[str, Any]],
        params: LLMRequestParams,
        case_id: str | None = None,
        prompt_version: str | None = None,
    ) -> LLMResponse:
        """Execute a single model turn and return a normalized LLMResponse."""
        ...


def canonical_json(data: Any) -> str:
    """Serialize data into stable, sorted-key compact JSON."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    """Compute hex SHA-256 digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_request_params_hash(params: LLMRequestParams) -> str:
    """Compute stable SHA-256 over LLMRequestParams."""
    return sha256_text(canonical_json(params.model_dump()))


def redact_messages_for_hash(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    """Redact message text/tool results (full) and tool args (secrets_only) for stable lookup."""
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        content_redacted, _ = redact_value(msg.content, mode="full")
        tool_calls_redacted: list[dict[str, Any]] = []
        for tc in msg.tool_calls:
            args_redacted, _ = redact_value(tc.arguments, mode="secrets_only")
            tool_calls_redacted.append({"name": tc.name, "arguments": args_redacted})
        normalized.append(
            {
                "role": msg.role,
                "content": content_redacted,
                "tool_calls": tool_calls_redacted,
                "tool_name": msg.tool_name,
            }
        )
    return normalized


def compute_canonical_redacted_request_sha256(
    provider: str,
    requested_model: str,
    params: LLMRequestParams,
    messages: Sequence[ChatMessage],
    tools: Sequence[dict[str, Any]],
) -> str:
    """Compute canonical lookup hash over redacted message history and request inputs."""
    payload = {
        "provider": provider,
        "requested_model": requested_model,
        "params": params.model_dump(),
        "messages": redact_messages_for_hash(messages),
        "tools": list(tools),
    }
    return sha256_text(canonical_json(payload))
