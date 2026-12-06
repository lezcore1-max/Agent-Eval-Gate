"""Optional live Google Gemini adapter via official google-genai SDK."""

import json
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import google.genai as genai
from google.genai import types
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from agent_eval_gate.llm.base import (
    ChatMessage,
    LLMRequestParams,
    LLMResponse,
    TokenUsage,
    ToolCallRequest,
)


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
                parts.append(types.Part.from_function_call(name=tc.name, args=tc.arguments))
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
    """Optional live LLM adapter backed by Google GenAI."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        client: Any | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("GeminiAdapter requires a non-empty api_key.")
        self.requested_model = model
        self.sdk_version = _google_genai_sdk_version()
        self._client = client if client is not None else genai.Client(api_key=api_key)

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1.0, min=1.0, max=8.0),
        retry=retry_if_exception_type((TimeoutError, ConnectionError, OSError)),
    )
    def _call_sdk(
        self,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
    ) -> Any:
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

        raw_response = self._call_sdk(contents=contents, config=config)
        resolved_model = getattr(raw_response, "model_version", None) or self.requested_model

        tool_calls: list[ToolCallRequest] = []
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
