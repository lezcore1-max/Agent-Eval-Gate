"""Optional live Google Gemini adapter with RPM/TPM/RPD rate-limit pacing."""

import base64
import json
import time
from collections import deque
from collections.abc import Callable, Sequence
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import google.genai as genai
from google.genai import errors as genai_errors
from google.genai import types
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from agent_eval_gate.llm.base import (
    ChatMessage,
    LLMRequestParams,
    LLMResponse,
    TokenUsage,
    ToolCallRequest,
)


class QuotaBudgetExceededError(RuntimeError):
    """Raised when configured daily/session request budget (RPD) is reached."""


def _is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        return code == 429 or (isinstance(code, int) and code >= 500)
    return False


class GeminiRateLimiter:
    """Sliding-window RPM/TPM pacer and RPD request-budget guard."""

    def __init__(
        self,
        rpm_limit: int = 12,
        tpm_limit: int = 200_000,
        rpd_limit: int = 450,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.rpm_limit = rpm_limit
        self.tpm_limit = tpm_limit
        self.rpd_limit = rpd_limit
        self._clock = clock
        self._sleep = sleeper
        self._request_times: deque[float] = deque()
        self._token_events: deque[tuple[float, int]] = deque()
        self.requests_used = 0

    def _prune(self, now: float) -> None:
        cutoff = now - 60.0
        while self._request_times and self._request_times[0] <= cutoff:
            self._request_times.popleft()
        while self._token_events and self._token_events[0][0] <= cutoff:
            self._token_events.popleft()

    def before_request(self, estimated_tokens: int = 500) -> None:
        """Enforce RPD guard and sleep as needed to stay within RPM/TPM ceilings."""
        if self.rpd_limit > 0 and self.requests_used >= self.rpd_limit:
            raise QuotaBudgetExceededError(
                f"Reached session RPD budget ({self.requests_used}/{self.rpd_limit} requests)."
            )

        now = self._clock()
        self._prune(now)

        if self.rpm_limit > 0 and len(self._request_times) >= self.rpm_limit:
            wait_sec = max(0.05, (self._request_times[0] + 60.05) - now)
            self._sleep(wait_sec)
            now = self._clock()
            self._prune(now)

        if self.tpm_limit > 0 and self._token_events:
            recent_tokens = sum(tok for _, tok in self._token_events)
            while self._token_events and (recent_tokens + estimated_tokens) > self.tpm_limit:
                oldest_ts, oldest_tok = self._token_events[0]
                wait_sec = max(0.05, (oldest_ts + 60.05) - now)
                self._sleep(wait_sec)
                now = self._clock()
                self._prune(now)
                recent_tokens = sum(tok for _, tok in self._token_events)

        self._request_times.append(now)
        self.requests_used += 1

    def record_usage(self, total_tokens: int) -> None:
        """Record observed token consumption in the 60-second sliding TPM window."""
        if total_tokens > 0:
            self._token_events.append((self._clock(), total_tokens))


def _google_genai_sdk_version() -> str:
    try:
        return f"google-genai=={version('google-genai')}"
    except PackageNotFoundError:
        return f"google-genai=={getattr(genai, '__version__', 'unknown')}"


def _to_gemini_tools(tools: Sequence[dict[str, Any]]) -> list[types.Tool]:
    declarations = [
        types.FunctionDeclaration(
            name=tool["name"],
            description=tool.get("description", ""),
            parameters_json_schema=tool.get("parameters", {}),
        )
        for tool in tools
    ]
    return [types.Tool(function_declarations=declarations)] if declarations else []


def _to_gemini_contents(
    messages: Sequence[ChatMessage],
) -> tuple[str | None, list[types.Content]]:
    system_parts: list[str] = []
    contents: list[types.Content] = []

    for msg in messages:
        if msg.role == "system":
            if msg.content:
                system_parts.append(msg.content)
            continue

        if msg.role == "user":
            contents.append(
                types.Content(role="user", parts=[types.Part.from_text(text=msg.content)])
            )
            continue

        if msg.role == "assistant":
            parts: list[types.Part] = []
            if msg.content:
                parts.append(types.Part.from_text(text=msg.content))
            for tc in msg.tool_calls:
                sig_bytes = (
                    base64.b64decode(tc.thought_signature) if tc.thought_signature else None
                )
                parts.append(
                    types.Part(
                        function_call=types.FunctionCall(name=tc.name, args=tc.arguments),
                        thought_signature=sig_bytes,
                    )
                )
            if parts:
                contents.append(types.Content(role="model", parts=parts))
            continue

        if msg.role == "tool":
            try:
                parsed = json.loads(msg.content) if msg.content else {}
                response_dict = parsed if isinstance(parsed, dict) else {"result": parsed}
            except json.JSONDecodeError:
                response_dict = {"result": msg.content}
            parts = [
                types.Part.from_function_response(
                    name=msg.tool_name or "unknown_tool",
                    response=response_dict,
                )
            ]
            contents.append(types.Content(role="user", parts=parts))

    system_instruction = "\n\n".join(system_parts) if system_parts else None
    return system_instruction, contents


class GeminiAdapter:
    """Optional live LLM adapter backed by Google GenAI with RPM/TPM/RPD pacing."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        client: Any | None = None,
        rate_limiter: GeminiRateLimiter | None = None,
        rpm_limit: int = 12,
        tpm_limit: int = 200_000,
        rpd_limit: int = 450,
    ) -> None:
        if not api_key.strip():
            raise ValueError("GeminiAdapter requires a non-empty api_key.")
        self.requested_model = model
        self.sdk_version = _google_genai_sdk_version()
        self._client = client if client is not None else genai.Client(api_key=api_key)
        self.rate_limiter = (
            rate_limiter
            if rate_limiter is not None
            else GeminiRateLimiter(
                rpm_limit=rpm_limit,
                tpm_limit=tpm_limit,
                rpd_limit=rpd_limit,
            )
        )

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2.0, min=2.0, max=30.0),
        retry=retry_if_exception(_is_retryable_error),
    )
    def _call_sdk(
        self,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
        estimated_tokens: int,
    ) -> Any:
        self.rate_limiter.before_request(estimated_tokens=estimated_tokens)
        return self._client.models.generate_content(
            model=self.requested_model,
            contents=contents,
            config=config,
        )

    def generate(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[dict[str, Any]],
        params: LLMRequestParams,
        case_id: str | None = None,
        prompt_version: str | None = None,
    ) -> LLMResponse:
        """Translate normalized chat history into a Gemini request and normalize output."""
        del case_id, prompt_version  # Live model runs receive only prompt + messages + tools.
        system_instruction, contents = _to_gemini_contents(messages)
        gemini_tools = _to_gemini_tools(tools)

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=params.temperature,
            max_output_tokens=params.max_output_tokens,
            tools=gemini_tools or None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

        char_count = sum(len(m.content) for m in messages)
        estimated_tokens = max(250, (char_count // 4) + 300)
        raw_response = self._call_sdk(
            contents=contents,
            config=config,
            estimated_tokens=estimated_tokens,
        )
        resolved_model = getattr(raw_response, "model_version", None) or self.requested_model

        tool_calls: list[ToolCallRequest] = []
        candidates = getattr(raw_response, "candidates", None) or []
        candidate_parts = (
            getattr(getattr(candidates[0], "content", None), "parts", None)
            if candidates
            else None
        )
        if candidate_parts:
            for idx, part in enumerate(candidate_parts):
                fc = getattr(part, "function_call", None)
                if fc is None:
                    continue
                args = dict(getattr(fc, "args", None) or {})
                call_id = getattr(fc, "id", None) or f"gemini_call_{idx}"
                raw_sig = getattr(part, "thought_signature", None)
                sig_b64 = base64.b64encode(raw_sig).decode("ascii") if raw_sig else None
                tool_calls.append(
                    ToolCallRequest(
                        call_id=str(call_id),
                        name=str(fc.name),
                        arguments=args,
                        thought_signature=sig_b64,
                    )
                )
        else:
            raw_calls = getattr(raw_response, "function_calls", None) or []
            for idx, fc in enumerate(raw_calls):
                args = dict(getattr(fc, "args", None) or {})
                call_id = getattr(fc, "id", None) or f"gemini_call_{idx}"
                tool_calls.append(
                    ToolCallRequest(
                        call_id=str(call_id),
                        name=str(fc.name),
                        arguments=args,
                    )
                )

        final_text = "" if tool_calls else str(getattr(raw_response, "text", None) or "")
        usage_meta = getattr(raw_response, "usage_metadata", None)
        input_tokens = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(usage_meta, "candidates_token_count", 0) or 0)
        total_tokens = int(
            getattr(usage_meta, "total_token_count", input_tokens + output_tokens)
            or (input_tokens + output_tokens)
        )
        self.rate_limiter.record_usage(total_tokens or estimated_tokens)

        return LLMResponse(
            requested_model=self.requested_model,
            resolved_model=str(resolved_model),
            sdk_version=self.sdk_version,
            source_mode="live",
            final_text=final_text,
            tool_calls=tool_calls,
            usage=TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
            ),
        )
