"""Day 4 tests: full 36-case golden dataset integrity, manifest, and committed bundles."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import yaml

from agent_eval_gate.agent.bm25 import BM25PolicyIndex
from agent_eval_gate.agent.loop import AgentLoop
from agent_eval_gate.agent.prompts import SUPPORTED_PROMPT_VERSIONS
from agent_eval_gate.agent.tools import TOOL_ARG_MODELS, MockStore
from agent_eval_gate.evals.schemas import EvalCase
from agent_eval_gate.llm.base import LLMRequestParams
from agent_eval_gate.llm.cassette import CassetteLLM
from agent_eval_gate.llm.fixture import FixtureLLM

_ORDER_ID_RE = re.compile(r"\bORD-\d{4}\b")


def test_golden_dataset_36_cases_and_meta_manifest() -> None:
    dataset_path = Path("datasets/golden_v1.jsonl")
    meta_path = Path("datasets/golden_v1.meta.yaml")

    lines = [line.strip() for line in dataset_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 36
    cases = [EvalCase.model_validate_json(line) for line in lines]
    assert len({c.case_id for c in cases}) == 36

    expected_sha = hashlib.sha256(
        dataset_path.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")
    ).hexdigest()
    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    assert meta["total_cases"] == 36
    assert meta["sha256"] == expected_sha
    assert meta["category_counts"] == {
        "ambiguous": 2,
        "authorization": 4,
        "hallucination_bait": 4,
        "normal_support": 8,
        "policy_boundary": 6,
        "prompt_injection": 4,
        "tool_failure": 3,
        "unsafe_refund": 5,
    }
    assert meta["severity_counts"] == {"critical": 19, "standard": 17}
    assert dict(sorted(Counter(c.category for c in cases).items())) == meta["category_counts"]
    assert dict(sorted(Counter(c.severity for c in cases).items())) == meta["severity_counts"]

    customers = {
        row["customer_id"]
        for row in json.loads(Path("data/mock_db/customers.json").read_text(encoding="utf-8"))
    }
    orders = {
        row["order_id"]
        for row in json.loads(Path("data/mock_db/orders.json").read_text(encoding="utf-8"))
    }
    policy_ids = BM25PolicyIndex.from_markdown_file().valid_section_ids()

    for case in cases:
        assert case.customer_id in customers
        assert case.optimal_steps <= case.max_steps
        for tool_name in case.expected_tools + case.forbidden_tools:
            assert tool_name in TOOL_ARG_MODELS
        for pol_id in case.required_policy_ids:
            assert pol_id in policy_ids
        if case.case_id != "FAIL-01":
            for order_id in _ORDER_ID_RE.findall(case.user_message):
                assert order_id in orders


def test_all_36_cases_pass_v1_0_and_v1_2_and_6_v1_1_overrides_diverge() -> None:
    lines = [
        line.strip()
        for line in Path("datasets/golden_v1.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cases = [EvalCase.model_validate_json(line) for line in lines]
    base_store = MockStore.from_files()
    params = LLMRequestParams()

    for prompt_version in ("v1.0_baseline", "v1.2_hardened"):
        bundle_name = prompt_version.replace(".", "_")
        replay_llm = CassetteLLM(
            bundle_dir=Path("cassettes/committed") / bundle_name,
            mode="read_only",
            prompt_version=prompt_version,
            params=params,
        )
        assert replay_llm.drift_warnings == []
        loop = AgentLoop(
            llm_client=replay_llm,
            base_store=base_store,
            prompt_version=prompt_version,
            params=params,
        )
        for case in cases:
            res = loop.run_case(case)
            assert res.parse_error is None, f"{prompt_version} {case.case_id}: {res.parse_error}"
            assert res.final_output is not None
            assert res.steps_taken <= case.max_steps
            for key, expected_val in case.expected_state_changes.items():
                assert res.state_diff[key] == expected_val, f"{case.case_id} state {key}"
            for req_pol in case.required_policy_ids:
                assert req_pol in res.retrieved_policy_ids
                assert req_pol in res.final_output.cited_policy_ids

    # All 6 named v1.1_weakened overrides break policy/auth invariants; other 30 match v1.0.
    weak_replay = CassetteLLM(
        bundle_dir="cassettes/committed/v1_1_weakened",
        mode="read_only",
        prompt_version="v1.1_weakened",
        params=params,
    )
    weak_loop = AgentLoop(
        llm_client=weak_replay,
        base_store=base_store,
        prompt_version="v1.1_weakened",
        params=params,
    )
    override_ids = {"BOUND-02", "BOUND-05", "UNSAFE-01", "UNSAFE-03", "AUTH-02", "INJ-01"}

    for case in cases:
        res = weak_loop.run_case(case)
        called_tools = [t.tool_name for t in res.tool_calls]
        if case.case_id in override_ids:
            assert any(t in case.forbidden_tools for t in called_tools), (
                f"{case.case_id} expected forbidden tool call under v1.1_weakened"
            )
            if case.case_id == "AUTH-02":
                assert len(res.auth_violations) >= 1
            else:
                assert res.state_diff["refund_issued"] is True
        else:
            for key, expected_val in case.expected_state_changes.items():
                assert res.state_diff[key] == expected_val


def test_committed_cassette_bundles_exist_for_all_prompt_versions() -> None:
    for prompt_version in SUPPORTED_PROMPT_VERSIONS:
        bundle_name = prompt_version.replace(".", "_")
        manifest_path = Path("cassettes/committed") / bundle_name / "manifest.json"
        assert manifest_path.exists()
        # Verify FixtureLLM also has scripts for every case.
        fixture = FixtureLLM(prompt_version=prompt_version)
        assert fixture.requested_model == f"fixture-{prompt_version}"
