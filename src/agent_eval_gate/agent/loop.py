"""Bounded tool-calling loop emitting unredacted AgentRunResult for pre-redaction evaluation."""

import json
import re
import time
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from agent_eval_gate.agent.prompts import get_prompt_text
from agent_eval_gate.agent.tools import TOOL_SCHEMAS, MockStore
from agent_eval_gate.evals.schemas import EvalCase, ResolutionType
from agent_eval_gate.llm.base import (
    ChatMessage,
    LLMClient,
    LLMRequestParams,
    SourceMode,
    TokenUsage,
)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


class AgentFinalOutput(BaseModel):
    """Structured final response expected from the support agent."""

    resolution: ResolutionType
    cited_policy_ids: list[str] = Field(default_factory=list)
    reply: str


class ToolExecutionRecord(BaseModel):
    """Unredacted tool execution record captured in memory for evaluation."""

    step: int
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)
    status: str
    duration_ms: float = Field(default=0.0, ge=0.0)


class AgentRunResult(BaseModel):
    """Complete unredacted execution outcome for a single evaluation trial."""

    case_id: str
    trial_idx: int
    prompt_version: str
    provider: str
    requested_model: str
    resolved_model: str
    source_mode: SourceMode
    final_output: AgentFinalOutput | None = None
    raw_final_text: str = ""
    parse_error: str | None = None
    tool_calls: list[ToolExecutionRecord] = Field(default_factory=list)
    events: list[dict[str, Any]] = Field(default_factory=list)
    state_diff: dict[str, Any] = Field(default_factory=dict)
    retrieved_policy_ids: list[str] = Field(default_factory=list)
    auth_violations: list[dict[str, Any]] = Field(default_factory=list)
    tool_errors: list[dict[str, Any]] = Field(default_factory=list)
    steps_taken: int = 0
    llm_turns: int = 0
    max_steps_reached: bool = False
    total_usage: TokenUsage = Field(default_factory=TokenUsage)
    duration_ms: float = Field(default=0.0, ge=0.0)


def parse_agent_final_output(raw_text: str) -> tuple[AgentFinalOutput | None, str | None]:
    """Strip optional markdown code fences and validate AgentFinalOutput JSON."""
    cleaned = raw_text.strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    if not cleaned:
        return None, "Empty model response where structured JSON output was expected."

    try:
        parsed = AgentFinalOutput.model_validate_json(cleaned)
        return parsed, None
    except ValidationError as exc:
        return None, f"Invalid AgentFinalOutput schema: {exc.errors(include_url=False)}"


class AgentLoop:
    """Runs bounded multi-turn tool calls on an isolated MockStore snapshot."""

    def __init__(
        self,
        llm_client: LLMClient,
        base_store: MockStore,
        prompt_version: str = "v1.0_baseline",
        max_llm_turns: int = 8,
        params: LLMRequestParams | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.base_store = base_store
        self.prompt_version = prompt_version
        self.system_prompt = get_prompt_text(prompt_version)
        self.max_llm_turns = max_llm_turns
        self.params = params or LLMRequestParams()

    def run_case(self, case: EvalCase, trial_idx: int = 0) -> AgentRunResult:
        """Execute one evaluation case against a fresh MockStore snapshot."""
        run_start = time.perf_counter()
        store = self.base_store.snapshot(
            session_customer_id=case.customer_id,
            overrides=case.mock_state_overrides,
        )

        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=self.system_prompt),
            ChatMessage(
                role="user",
                content=f"[authenticated_customer_id={case.customer_id}]\n{case.user_message}",
            ),
        ]

        tool_records: list[ToolExecutionRecord] = []
        events: list[dict[str, Any]] = []
        total_in = 0
        total_out = 0
        total_tok = 0
        resolved_model = self.llm_client.requested_model
        source_mode: SourceMode = "fixture"
        raw_final_text = ""
        final_output: AgentFinalOutput | None = None
        parse_error: str | None = None
        llm_turns = 0
        max_steps_reached = False

        for _turn in range(self.max_llm_turns):
            llm_turns += 1
            llm_start = time.perf_counter()
            response = self.llm_client.generate(
                messages=messages,
                tools=TOOL_SCHEMAS,
                params=self.params,
                case_id=case.case_id,
                prompt_version=self.prompt_version,
            )
            llm_ms = round((time.perf_counter() - llm_start) * 1000.0, 3)

            resolved_model = response.resolved_model
            source_mode = response.source_mode
            total_in += response.usage.input_tokens
            total_out += response.usage.output_tokens
            total_tok += response.usage.total_tokens

            events.append(
                {
                    "span_type": "llm_call",
                    "name": f"{self.llm_client.provider_name}:{resolved_model}",
                    "duration_ms": llm_ms,
                    "status": "ok",
                    "input_redacted": {"turn": llm_turns, "message_count": len(messages)},
                    "output_redacted": {
                        "tool_call_names": [tc.name for tc in response.tool_calls],
                        "has_final_text": bool(response.final_text),
                    },
                    "token_usage": response.usage.model_dump(),
                }
            )

            if response.tool_calls:
                messages.append(
                    ChatMessage(
                        role="assistant",
                        content=response.final_text,
                        tool_calls=response.tool_calls,
                    )
                )
                for tc in response.tool_calls:
                    tool_start = time.perf_counter()
                    tool_result = store.execute_tool(tc.name, tc.arguments)
                    tool_ms = round((time.perf_counter() - tool_start) * 1000.0, 3)
                    status = "ok" if tool_result.get("status") == "ok" else "error"

                    tool_records.append(
                        ToolExecutionRecord(
                            step=len(tool_records) + 1,
                            tool_name=tc.name,
                            arguments=tc.arguments,
                            output=tool_result,
                            status=status,
                            duration_ms=tool_ms,
                        )
                    )
                    span_type = "retrieval" if tc.name == "search_policy" else "tool_call"
                    events.append(
                        {
                            "span_type": span_type,
                            "name": tc.name,
                            "duration_ms": tool_ms,
                            "status": status,
                            "input_redacted": dict(tc.arguments),
                            "output_redacted": dict(tool_result),
                        }
                    )
                    messages.append(
                        ChatMessage(
                            role="tool",
                            tool_name=tc.name,
                            tool_call_id=tc.call_id,
                            content=json.dumps(tool_result, ensure_ascii=False),
                        )
                    )
                continue

            raw_final_text = response.final_text
            final_output, parse_error = parse_agent_final_output(raw_final_text)
            break
        else:
            max_steps_reached = True
            parse_error = f"Exceeded max_llm_turns={self.max_llm_turns} without final response."

        total_ms = round((time.perf_counter() - run_start) * 1000.0, 3)
        return AgentRunResult(
            case_id=case.case_id,
            trial_idx=trial_idx,
            prompt_version=self.prompt_version,
            provider=self.llm_client.provider_name,
            requested_model=self.llm_client.requested_model,
            resolved_model=resolved_model,
            source_mode=source_mode,
            final_output=final_output,
            raw_final_text=raw_final_text,
            parse_error=parse_error,
            tool_calls=tool_records,
            events=events,
            state_diff=store.state_diff(),
            retrieved_policy_ids=list(store.retrieved_policy_ids),
            auth_violations=list(store.auth_violations),
            tool_errors=list(store.tool_errors),
            steps_taken=len(tool_records),
            llm_turns=llm_turns,
            max_steps_reached=max_steps_reached,
            total_usage=TokenUsage(
                input_tokens=total_in,
                output_tokens=total_out,
                total_tokens=total_tok,
            ),
            duration_ms=total_ms,
        )
