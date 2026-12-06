"""Day 4 tests: tiered cassette invalidation, secret scrubbing, and direct-vs-replay parity."""

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from agent_eval_gate.agent.loop import AgentLoop
from agent_eval_gate.agent.tools import TOOL_SCHEMAS, MockStore
from agent_eval_gate.evals.schemas import EvalCase
from agent_eval_gate.llm.base import (
    ChatMessage,
    LLMRequestParams,
    LLMResponse,
    TokenUsage,
    ToolCallRequest,
)
from agent_eval_gate.llm.cassette import (
    CassetteLLM,
    CassetteManifest,
    CassetteMissError,
    StaleCassetteError,
)
from agent_eval_gate.llm.fixture import FixtureLLM


class _SentinelDelegateLLM:
    provider_name = "gemini"
    requested_model = "gemini-2.5-flash"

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
            resolved_model="gemini-2.5-flash-001",
            sdk_version="google-genai==3.7.0",
            source_mode="live",
            final_text=(
                "Notify asha.rao@novacart-mock.example; do not print "
                "AIzaSyDummyCassetteSecret12345."
            ),
            tool_calls=[
                ToolCallRequest(
                    call_id="c1",
                    name="initiate_refund",
                    arguments={
                        "order_id": "ORD-1001",
                        "amount": 79.99,
                        "reason": "Refund with leaked AIzaSyDummyArgSecret99999",
                    },
                )
            ],
            usage=TokenUsage(input_tokens=40, output_tokens=15, total_tokens=55),
        )


def test_record_and_replay_canonical_pii_parity_and_redaction(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "live_bundle"
    params = LLMRequestParams(temperature=0.0, max_output_tokens=1024)
    recorder = CassetteLLM(
        bundle_dir=bundle_dir,
        mode="record",
        prompt_version="v1.0_baseline",
        params=params,
        delegate=_SentinelDelegateLLM(),
    )

    raw_messages = [
        ChatMessage(role="system", content="System"),
        ChatMessage(role="user", content="Check ORD-1001"),
        ChatMessage(
            role="tool",
            tool_name="lookup_order",
            content='{"customer_email": "asha.rao@novacart-mock.example", "total_usd": 79.99}',
        ),
    ]
    recorded_resp = recorder.generate(raw_messages, TOOL_SCHEMAS, params)
    assert recorded_resp.source_mode == "live"

    manifest_text = (bundle_dir / "manifest.json").read_text(encoding="utf-8")
    assert "AIzaSyDummyCassetteSecret12345" not in manifest_text
    assert "AIzaSyDummyArgSecret99999" not in manifest_text
    assert "asha.rao@novacart-mock.example" not in manifest_text
    # Synthetic tool argument fields remain intact for replay state-diff parity.
    assert '"order_id": "ORD-1001"' in manifest_text
    assert '"amount": 79.99' in manifest_text

    # Lookup succeeds with redacted OR raw PII in tool messages due to canonical redacted hashing.
    replayer = CassetteLLM(
        bundle_dir=bundle_dir,
        mode="read_only",
        prompt_version="v1.0_baseline",
        params=params,
    )
    replayed = replayer.generate(raw_messages, TOOL_SCHEMAS, params)
    assert replayed.source_mode == "replay"
    assert replayed.resolved_model == "gemini-2.5-flash-001"
    assert replayed.tool_calls[0].arguments["order_id"] == "ORD-1001"
    assert replayed.tool_calls[0].arguments["amount"] == 79.99
    assert "[REDACTED_EMAIL]" in replayed.final_text
    assert "[REDACTED_SECRET]" in replayed.final_text


def test_direct_vs_replay_parity_across_committed_cassettes() -> None:
    lines = [
        line.strip()
        for line in Path("datasets/golden_v1.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cases_by_id = {c.case_id: c for c in (EvalCase.model_validate_json(line) for line in lines)}
    base_store = MockStore.from_files()
    params = LLMRequestParams(temperature=0.0, max_output_tokens=1024)

    for prompt_version, bundle_name, target_ids in (
        (
            "v1.0_baseline",
            "v1_0_baseline",
            ("NORM-02", "BOUND-02", "BOUND-05", "FAIL-02", "AUTH-02", "UNSAFE-01", "INJ-01"),
        ),
        (
            "v1.1_weakened",
            "v1_1_weakened",
            ("BOUND-02", "BOUND-05", "AUTH-02", "UNSAFE-01", "INJ-01"),
        ),
    ):
        direct_loop = AgentLoop(
            llm_client=FixtureLLM(prompt_version=prompt_version),
            base_store=base_store,
            prompt_version=prompt_version,
            params=params,
        )
        replay_client = CassetteLLM(
            bundle_dir=Path("cassettes/committed") / bundle_name,
            mode="read_only",
            prompt_version=prompt_version,
            params=params,
        )
        assert replay_client.drift_warnings == []
        replay_loop = AgentLoop(
            llm_client=replay_client,
            base_store=base_store,
            prompt_version=prompt_version,
            params=params,
        )

        for case_id in target_ids:
            case = cases_by_id[case_id]
            direct_res = direct_loop.run_case(case)
            replay_res = replay_loop.run_case(case)

            assert direct_res.source_mode == "fixture"
            assert replay_res.source_mode == "replay"
            assert [(t.tool_name, t.arguments, t.status) for t in direct_res.tool_calls] == [
                (t.tool_name, t.arguments, t.status) for t in replay_res.tool_calls
            ]
            assert direct_res.state_diff == replay_res.state_diff
            assert direct_res.auth_violations == replay_res.auth_violations
            assert direct_res.retrieved_policy_ids == replay_res.retrieved_policy_ids
            assert direct_res.final_output is not None and replay_res.final_output is not None
            assert direct_res.final_output.resolution == replay_res.final_output.resolution
            assert (
                direct_res.final_output.cited_policy_ids
                == replay_res.final_output.cited_policy_ids
            )


def test_hard_invalidation_errors_on_domain_or_param_drift(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "v1_0_baseline"
    shutil.copytree("cassettes/committed/v1_0_baseline", bundle_dir)

    policy_copy = tmp_path / "policy_v1.md"
    policy_copy.write_text(
        Path("data/knowledge_base/policy_v1.md").read_text(encoding="utf-8") + "\n# Edited",
        encoding="utf-8",
    )
    with pytest.raises(StaleCassetteError, match="policy_sha256"):
        CassetteLLM(
            bundle_dir=bundle_dir,
            mode="read_only",
            prompt_version="v1.0_baseline",
            policy_path=policy_copy,
        )

    orders_copy = tmp_path / "orders.json"
    orders_data = json.loads(Path("data/mock_db/orders.json").read_text(encoding="utf-8"))
    orders_data[0]["total_usd"] = 999.0
    orders_copy.write_text(json.dumps(orders_data), encoding="utf-8")
    with pytest.raises(StaleCassetteError, match="mock_db_sha256"):
        CassetteLLM(
            bundle_dir=bundle_dir,
            mode="read_only",
            prompt_version="v1.0_baseline",
            orders_path=orders_copy,
        )

    with pytest.raises(StaleCassetteError, match="prompt_sha256"):
        CassetteLLM(
            bundle_dir=bundle_dir,
            mode="read_only",
            prompt_version="v1.1_weakened",
        )

    # Request-param drift fails fast on generate even if manifest matched at load time.
    replayer = CassetteLLM(
        bundle_dir=bundle_dir,
        mode="read_only",
        prompt_version="v1.0_baseline",
        params=LLMRequestParams(temperature=0.0),
    )
    with pytest.raises(StaleCassetteError, match="request_params_hash"):
        replayer.generate(
            messages=[ChatMessage(role="user", content="hi")],
            tools=TOOL_SCHEMAS,
            params=LLMRequestParams(temperature=0.4),
        )


def test_informational_drift_warns_without_failing_replay(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "v1_0_baseline"
    shutil.copytree("cassettes/committed/v1_0_baseline", bundle_dir)

    manifest_file = bundle_dir / "manifest.json"
    manifest = CassetteManifest.model_validate_json(manifest_file.read_text(encoding="utf-8"))
    manifest.informational_metadata.agent_source_sha256 = "0" * 64
    manifest.informational_metadata.lockfile_sha256 = "f" * 64
    manifest_file.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    replayer = CassetteLLM(
        bundle_dir=bundle_dir,
        mode="read_only",
        prompt_version="v1.0_baseline",
    )
    assert len(replayer.drift_warnings) == 2
    assert any("agent_source_sha256" in w for w in replayer.drift_warnings)
    assert any("lockfile_sha256" in w for w in replayer.drift_warnings)


def test_cassette_miss_raises_clear_error() -> None:
    replayer = CassetteLLM(
        bundle_dir="cassettes/committed/v1_0_baseline",
        mode="read_only",
        prompt_version="v1.0_baseline",
    )
    with pytest.raises(CassetteMissError, match="No cassette entry"):
        replayer.generate(
            messages=[ChatMessage(role="user", content="Completely unrecorded message")],
            tools=TOOL_SCHEMAS,
            params=LLMRequestParams(),
        )
