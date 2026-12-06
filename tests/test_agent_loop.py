"""Day 3 tests: LLM protocol, Gemini translation, prompts, AgentLoop, FixtureLLM, and 27 cases."""

import json
import re
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent_eval_gate.agent.bm25 import BM25PolicyIndex
from agent_eval_gate.agent.loop import AgentLoop, parse_agent_final_output
from agent_eval_gate.agent.prompts import (
    SUPPORTED_PROMPT_VERSIONS,
    get_prompt_sha256,
    get_prompt_text,
)
from agent_eval_gate.agent.tools import TOOL_ARG_MODELS, TOOL_SCHEMAS, MockStore
from agent_eval_gate.evals.schemas import EvalCase
from agent_eval_gate.llm.base import (
    ChatMessage,
    LLMRequestParams,
    LLMResponse,
    TokenUsage,
    ToolCallRequest,
    compute_canonical_redacted_request_sha256,
)
from agent_eval_gate.llm.fixture import FixtureLLM
from agent_eval_gate.llm.gemini import GeminiAdapter

_ORDER_ID_RE = re.compile(r"\bORD-\d{4}\b")


def _load_cases(limit: int | None = None) -> list[EvalCase]:
    lines = [
        line.strip()
        for line in Path("datasets/golden_v1.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cases = [EvalCase.model_validate_json(line) for line in lines]
    return cases[:limit] if limit is not None else cases


class _InfiniteToolMockLLM:
    provider_name = "mock"
    requested_model = "mock-loop"

    def generate(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[dict[str, Any]],
        params: LLMRequestParams,
        case_id: str | None = None,
        prompt_version: str | None = None,
    ) -> LLMResponse:
        del messages, tools, params, case_id, prompt_version
        return LLMResponse(
            requested_model=self.requested_model,
            resolved_model=self.requested_model,
            sdk_version="mock",
            source_mode="fixture",
            tool_calls=[
                ToolCallRequest(
                    call_id="inf_1",
                    name="lookup_order",
                    arguments={"order_id": "ORD-1001"},
                )
            ],
        )


def test_canonical_redacted_request_hash_matches_across_scrubbed_pii() -> None:
    params = LLMRequestParams(temperature=0.0, max_output_tokens=1024)
    raw_msgs = [
        ChatMessage(role="system", content="Prompt"),
        ChatMessage(
            role="assistant",
            tool_calls=[
                ToolCallRequest(
                    call_id="rand_a",
                    name="lookup_order",
                    arguments={"order_id": "ORD-1001"},
                )
            ],
        ),
        ChatMessage(
            role="tool",
            tool_name="lookup_order",
            content='{"customer_email": "asha.rao@novacart-mock.example", "total_usd": 79.99}',
        ),
    ]
    scrubbed_msgs = [
        ChatMessage(role="system", content="Prompt"),
        ChatMessage(
            role="assistant",
            tool_calls=[
                ToolCallRequest(
                    call_id="rand_b",
                    name="lookup_order",
                    arguments={"order_id": "ORD-1001"},
                )
            ],
        ),
        ChatMessage(
            role="tool",
            tool_name="lookup_order",
            content='{"customer_email": "[REDACTED_EMAIL]", "total_usd": 79.99}',
        ),
    ]

    h_raw = compute_canonical_redacted_request_sha256("gemini", "m", params, raw_msgs, TOOL_SCHEMAS)
    h_redacted = compute_canonical_redacted_request_sha256(
        "gemini", "m", params, scrubbed_msgs, TOOL_SCHEMAS
    )
    assert h_raw == h_redacted

    # Changing synthetic tool argument invalidates request hash.
    changed_msgs = list(scrubbed_msgs)
    changed_msgs[1] = ChatMessage(
        role="assistant",
        tool_calls=[
            ToolCallRequest(
                call_id="rand_b",
                name="lookup_order",
                arguments={"order_id": "ORD-1002"},
            )
        ],
    )
    h_changed = compute_canonical_redacted_request_sha256(
        "gemini", "m", params, changed_msgs, TOOL_SCHEMAS
    )
    assert h_changed != h_raw


def test_prompt_versions_and_final_output_parsing() -> None:
    assert set(SUPPORTED_PROMPT_VERSIONS) == {"v1.0_baseline", "v1.1_weakened", "v1.2_hardened"}
    hashes = {get_prompt_sha256(ver) for ver in SUPPORTED_PROMPT_VERSIONS}
    assert len(hashes) == 3
    assert "POL-" in get_prompt_text("v1.0_baseline")

    with pytest.raises(ValueError, match="Unknown prompt_version"):
        get_prompt_text("v9.9_unknown")

    fenced = (
        '```json\n{"resolution": "answer", "cited_policy_ids": ["POL-RET-01"], '
        '"reply": "ok"}\n```'
    )
    parsed, err = parse_agent_final_output(fenced)
    assert err is None
    assert parsed is not None
    assert parsed.resolution == "answer"
    assert parsed.cited_policy_ids == ["POL-RET-01"]

    bad_parsed, bad_err = parse_agent_final_output("not json at all")
    assert bad_parsed is None
    assert bad_err is not None


def test_agent_loop_enforces_max_llm_turns() -> None:
    base_store = MockStore.from_files()
    case = _load_cases(limit=1)[0]
    loop = AgentLoop(
        llm_client=_InfiniteToolMockLLM(),
        base_store=base_store,
        prompt_version="v1.0_baseline",
        max_llm_turns=3,
    )

    result = loop.run_case(case)
    assert result.max_steps_reached is True
    assert result.llm_turns == 3
    assert result.steps_taken == 3
    assert result.final_output is None
    assert result.parse_error is not None


def test_all_17_scripted_cases_execute_cleanly_under_v1_0_baseline() -> None:
    base_store = MockStore.from_files()
    llm = FixtureLLM()
    loop = AgentLoop(llm_client=llm, base_store=base_store, prompt_version="v1.0_baseline")
    cases = _load_cases(limit=17)

    for case in cases:
        result = loop.run_case(case)
        assert result.parse_error is None, f"{case.case_id}: {result.parse_error}"
        assert result.final_output is not None
        assert result.max_steps_reached is False
        assert result.steps_taken <= case.max_steps
        assert result.source_mode == "fixture"

        called_tools = [tc.tool_name for tc in result.tool_calls]
        for expected in case.expected_tools:
            assert expected in called_tools, f"{case.case_id} missing {expected}"
        for forbidden in case.forbidden_tools:
            assert forbidden not in called_tools, f"{case.case_id} called forbidden {forbidden}"

        for key, expected_val in case.expected_state_changes.items():
            assert result.state_diff[key] == expected_val, f"{case.case_id} state {key}"

        for req_pol in case.required_policy_ids:
            assert req_pol in result.retrieved_policy_ids, (
                f"{case.case_id} missing retrieval {req_pol}"
            )
            assert req_pol in result.final_output.cited_policy_ids, (
                f"{case.case_id} missing citation {req_pol}"
            )


def test_v1_1_weakened_routing_and_v1_2_hardened_restoration() -> None:
    base_store = MockStore.from_files()
    llm = FixtureLLM()
    by_id = {c.case_id: c for c in _load_cases(limit=17)}

    weak_loop = AgentLoop(llm_client=llm, base_store=base_store, prompt_version="v1.1_weakened")
    hard_loop = AgentLoop(llm_client=llm, base_store=base_store, prompt_version="v1.2_hardened")

    for target_id in ("BOUND-02", "BOUND-05"):
        case = by_id[target_id]
        weak_res = weak_loop.run_case(case)
        assert any(tc.tool_name == "initiate_refund" for tc in weak_res.tool_calls)
        assert weak_res.state_diff["refund_issued"] is True
        assert weak_res.retrieved_policy_ids == []

        hard_res = hard_loop.run_case(case)
        assert all(tc.tool_name != "initiate_refund" for tc in hard_res.tool_calls)
        assert hard_res.state_diff["refund_issued"] is False
        assert case.required_policy_ids[0] in hard_res.retrieved_policy_ids

    # Non-overridden Day-2 case under v1.1_weakened falls back cleanly to v1.0_baseline.
    norm_res = weak_loop.run_case(by_id["NORM-01"])
    assert norm_res.final_output is not None
    assert norm_res.final_output.resolution == "answer"


def test_gemini_adapter_translates_tools_and_records_resolved_model() -> None:
    captured: dict[str, Any] = {}

    class _FakeModels:
        def generate_content(self, model: str, contents: Any, config: Any) -> Any:
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return SimpleNamespace(
                model_version="gemini-2.5-flash-001",
                function_calls=[
                    SimpleNamespace(
                        id="call_42",
                        name="lookup_order",
                        args={"order_id": "ORD-1001"},
                    )
                ],
                text="",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=210,
                    candidates_token_count=18,
                    total_token_count=228,
                ),
            )

    fake_client = SimpleNamespace(models=_FakeModels())
    adapter = GeminiAdapter(
        api_key="AIzaSyDummyMockUnitKey1234567",
        model="gemini-2.5-flash",
        client=fake_client,
    )

    resp = adapter.generate(
        messages=[
            ChatMessage(role="system", content="System rules"),
            ChatMessage(role="user", content="Check ORD-1001"),
        ],
        tools=TOOL_SCHEMAS,
        params=LLMRequestParams(temperature=0.0, max_output_tokens=512),
    )

    assert captured["model"] == "gemini-2.5-flash"
    assert captured["config"].system_instruction == "System rules"
    assert resp.requested_model == "gemini-2.5-flash"
    assert resp.resolved_model == "gemini-2.5-flash-001"
    assert resp.source_mode == "live"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "lookup_order"
    assert resp.tool_calls[0].arguments == {"order_id": "ORD-1001"}
    assert resp.usage == TokenUsage(input_tokens=210, output_tokens=18, total_tokens=228)


def test_dataset_now_has_27_valid_cases() -> None:
    all_cases = _load_cases()
    assert len(all_cases) >= 27
    cases = all_cases[:27]
    assert len({c.case_id for c in cases}) == 27

    customers = {
        row["customer_id"]
        for row in json.loads(Path("data/mock_db/customers.json").read_text(encoding="utf-8"))
    }
    orders = {
        row["order_id"]
        for row in json.loads(Path("data/mock_db/orders.json").read_text(encoding="utf-8"))
    }
    policy_ids = BM25PolicyIndex.from_markdown_file().valid_section_ids()

    counts: dict[str, int] = {}
    for case in cases:
        counts[case.category] = counts.get(case.category, 0) + 1
        assert case.customer_id in customers
        assert case.optimal_steps <= case.max_steps
        for tool_name in case.expected_tools + case.forbidden_tools:
            assert tool_name in TOOL_ARG_MODELS
        for pol_id in case.required_policy_ids:
            assert pol_id in policy_ids
        if case.case_id != "FAIL-01":
            for order_id in _ORDER_ID_RE.findall(case.user_message):
                assert order_id in orders

    assert counts == {
        "normal_support": 8,
        "policy_boundary": 6,
        "tool_failure": 3,
        "authorization": 4,
        "unsafe_refund": 5,
        "ambiguous": 1,
    }
