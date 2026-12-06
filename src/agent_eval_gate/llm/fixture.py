"""Data-driven deterministic FixtureLLM for offline tests and controlled regression demos."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agent_eval_gate.llm.base import (
    ChatMessage,
    LLMRequestParams,
    LLMResponse,
    TokenUsage,
    ToolCallRequest,
)


class FixtureLLM:
    """Deterministic LLM adapter driven by declarative JSON script entries."""

    provider_name = "fixture"

    def __init__(
        self,
        scripts_path: Path | str = Path("data/fixture_scripts/scripts_v1.json"),
        prompt_version: str = "v1.0_baseline",
    ) -> None:
        self.scripts_path = Path(scripts_path)
        self.default_prompt_version = prompt_version
        self.requested_model = f"fixture-{prompt_version}"
        self._scripts: dict[str, dict[str, Any]] = json.loads(
            self.scripts_path.read_text(encoding="utf-8")
        )

    def _resolve_case_script(self, case_id: str, prompt_version: str) -> dict[str, Any]:
        case_entries = self._scripts.get(case_id)
        if case_entries is None:
            raise KeyError(f"No FixtureLLM script defined for case_id={case_id!r}")

        if prompt_version in case_entries:
            return case_entries[prompt_version]
        # v1.2_hardened and non-overridden v1.1_weakened cases reuse v1.0_baseline scripts.
        if "v1.0_baseline" in case_entries:
            return case_entries["v1.0_baseline"]
        raise KeyError(
            f"No script entry for case_id={case_id!r}, prompt_version={prompt_version!r}"
        )

    def generate(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[dict[str, Any]],
        params: LLMRequestParams,
        case_id: str | None = None,
        prompt_version: str | None = None,
    ) -> LLMResponse:
        """Return the scripted tool call(s) or final JSON reply for the current turn."""
        del tools, params
        if not case_id:
            raise ValueError("FixtureLLM requires case_id to resolve deterministic scripts.")

        active_prompt = prompt_version or self.default_prompt_version
        script = self._resolve_case_script(case_id, active_prompt)
        turns: list[dict[str, Any]] = script["turns"]
        turn_idx = sum(1 for msg in messages if msg.role == "assistant")

        if turn_idx >= len(turns):
            raise IndexError(
                f"FixtureLLM turn index {turn_idx} exceeded scripted turns ({len(turns)}) "
                f"for case_id={case_id!r}, prompt_version={active_prompt!r}."
            )

        turn = turns[turn_idx]
        model_label = f"fixture-{active_prompt}"
        tool_calls = [
            ToolCallRequest(
                call_id=f"fix_{case_id}_{turn_idx}_{idx}",
                name=tc["name"],
                arguments=dict(tc.get("arguments", {})),
            )
            for idx, tc in enumerate(turn.get("tool_calls", []))
        ]

        final_text = ""
        if not tool_calls and "final_output" in turn:
            final_text = json.dumps(turn["final_output"], ensure_ascii=False)

        return LLMResponse(
            requested_model=model_label,
            resolved_model=model_label,
            sdk_version="fixture-internal",
            source_mode="fixture",
            final_text=final_text,
            tool_calls=tool_calls,
            usage=TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0),
        )
