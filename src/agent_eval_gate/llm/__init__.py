"""LLM provider protocol, canonical request hashing, Gemini adapter, FixtureLLM, and cassettes."""

from agent_eval_gate.llm.base import (
    ChatMessage,
    LLMClient,
    LLMRequestParams,
    LLMResponse,
    TokenUsage,
    ToolCallRequest,
    canonical_json,
    compute_canonical_redacted_request_sha256,
    compute_request_params_hash,
    sha256_text,
)
from agent_eval_gate.llm.cassette import (
    CassetteEntry,
    CassetteLLM,
    CassetteManifest,
    CassetteMissError,
    HardInvalidationKeys,
    InformationalMetadata,
    StaleCassetteError,
)
from agent_eval_gate.llm.fixture import FixtureLLM
from agent_eval_gate.llm.gemini import GeminiAdapter

__all__ = [
    "CassetteEntry",
    "CassetteLLM",
    "CassetteManifest",
    "CassetteMissError",
    "ChatMessage",
    "FixtureLLM",
    "GeminiAdapter",
    "HardInvalidationKeys",
    "InformationalMetadata",
    "LLMClient",
    "LLMRequestParams",
    "LLMResponse",
    "StaleCassetteError",
    "TokenUsage",
    "ToolCallRequest",
    "canonical_json",
    "compute_canonical_redacted_request_sha256",
    "compute_request_params_hash",
    "sha256_text",
]
