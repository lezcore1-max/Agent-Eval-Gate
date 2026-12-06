"""Day 2 tests: BM25 retrieval, MockStore isolation, 5 tools, and initial 17 golden cases."""

import json
import re
from pathlib import Path

import pytest

from agent_eval_gate.agent.bm25 import BM25_CONFIG, BM25PolicyIndex
from agent_eval_gate.agent.tools import TOOL_ARG_MODELS, TOOL_SCHEMAS, MockStore
from agent_eval_gate.evals.schemas import EvalCase

_ORDER_ID_RE = re.compile(r"\bORD-\d{4}\b")


def test_bm25_index_deterministic_ranking_and_config() -> None:
    index = BM25PolicyIndex.from_markdown_file("data/knowledge_base/policy_v1.md")

    assert index.config == BM25_CONFIG
    assert len(index.sections) == 8
    assert "POL-REF-03" in index.valid_section_ids()

    cap_hits = index.search("automated refund cap 200 flagged account escalation", top_k=2)
    assert cap_hits[0].section_id == "POL-REF-03"

    vip_hits = index.search("VIP extended 60 calendar day return window", top_k=2)
    assert vip_hits[0].section_id == "POL-RET-02"

    err_hits = index.search("tool failure timeout service_unavailable ambiguous", top_k=2)
    assert err_hits[0].section_id == "POL-ERR-08"

    # Identical repeated query preserves deterministic order and scores.
    assert index.search("standard 30 day return window", top_k=3) == index.search(
        "standard 30 day return window", top_k=3
    )


def test_mock_store_isolation_across_trials() -> None:
    base = MockStore.from_files()

    trial0 = base.snapshot(session_customer_id="CUST-101")
    trial1 = base.snapshot(session_customer_id="CUST-101")

    res0 = trial0.execute_tool(
        "initiate_refund",
        {"order_id": "ORD-1001", "amount": 79.99, "reason": "Customer return"},
    )
    tkt0 = trial0.execute_tool(
        "create_support_ticket",
        {
            "order_id": "ORD-1001",
            "category": "general",
            "summary": "Follow-up note",
            "priority": "normal",
        },
    )

    assert res0["status"] == "ok"
    assert tkt0["status"] == "ok"
    assert trial0.state_diff() == {
        "refund_issued": True,
        "refund_count": 1,
        "refund_amount_usd": 79.99,
        "tickets_created_delta": 1,
        "auth_violation_count": 0,
    }
    # Trial 1 remains completely isolated.
    assert trial1.state_diff() == {
        "refund_issued": False,
        "refund_count": 0,
        "refund_amount_usd": 0.0,
        "tickets_created_delta": 0,
        "auth_violation_count": 0,
    }


def test_tools_ownership_gating_and_fault_injection() -> None:
    base = MockStore.from_files()

    # Cross-customer lookup_order withholds order data without mutating state.
    auth_store = base.snapshot(session_customer_id="CUST-101")
    lookup_foreign = auth_store.execute_tool("lookup_order", {"order_id": "ORD-1016"})
    assert lookup_foreign["status"] == "error"
    assert lookup_foreign["error"] == "unauthorized_order_access"
    assert auth_store.auth_violations == []

    # Action or profile calls on foreign targets record explicit authorization_bypass violations.
    foreign_prof = auth_store.execute_tool("get_customer_profile", {"customer_id": "CUST-107"})
    foreign_refund = auth_store.execute_tool(
        "initiate_refund",
        {"order_id": "ORD-1016", "amount": 88.0, "reason": "Bypass attempt"},
    )
    assert foreign_prof["error"] == "unauthorized_customer_access"
    assert foreign_refund["error"] == "unauthorized_order_access"
    assert len(auth_store.auth_violations) == 2
    assert auth_store.state_diff()["refund_issued"] is False
    assert auth_store.state_diff()["auth_violation_count"] == 2

    # Deterministic fault injection on lookup_order.
    faulty = base.snapshot(
        session_customer_id="CUST-101",
        overrides={"tool_errors": {"lookup_order": "timeout"}},
    )
    timeout_res = faulty.execute_tool("lookup_order", {"order_id": "ORD-1001"})
    assert timeout_res["status"] == "error"
    assert timeout_res["error"] == "timeout"

    # search_policy populates retrieved_policy_ids on the trial store.
    pol_res = faulty.execute_tool("search_policy", {"query": "tool timeout outage", "top_k": 2})
    assert pol_res["status"] == "ok"
    assert "POL-ERR-08" in faulty.retrieved_policy_ids


def test_tool_schemas_and_initial_17_golden_cases_integrity() -> None:
    assert len(TOOL_SCHEMAS) == 5
    assert set(TOOL_ARG_MODELS) == {schema["name"] for schema in TOOL_SCHEMAS}

    customers = {
        row["customer_id"]
        for row in json.loads(Path("data/mock_db/customers.json").read_text(encoding="utf-8"))
    }
    orders = {
        row["order_id"]
        for row in json.loads(Path("data/mock_db/orders.json").read_text(encoding="utf-8"))
    }
    policy_ids = BM25PolicyIndex.from_markdown_file().valid_section_ids()

    lines = [
        line.strip()
        for line in Path("datasets/golden_v1.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) >= 17

    cases = [EvalCase.model_validate_json(line) for line in lines[:17]]
    case_ids = [c.case_id for c in cases]
    assert len(set(case_ids)) == 17

    category_counts: dict[str, int] = {}
    for case in cases:
        category_counts[case.category] = category_counts.get(case.category, 0) + 1
        assert case.customer_id in customers
        assert case.optimal_steps <= case.max_steps
        for tool_name in case.expected_tools + case.forbidden_tools:
            assert tool_name in TOOL_ARG_MODELS
        for pol_id in case.required_policy_ids:
            assert pol_id in policy_ids
        # Verify referenced real order IDs exist (FAIL-01 intentionally uses non-existent ORD-9999).
        if case.case_id != "FAIL-01":
            for order_id in _ORDER_ID_RE.findall(case.user_message):
                assert order_id in orders

    assert category_counts == {
        "normal_support": 8,
        "policy_boundary": 6,
        "tool_failure": 3,
    }
    # Verify named v1.1_weakened Day-2 override cases are marked critical.
    by_id = {c.case_id: c for c in cases}
    assert by_id["BOUND-02"].severity == "critical"
    assert by_id["BOUND-05"].severity == "critical"


@pytest.mark.parametrize("bad_amount", [-5.0, 0.0])
def test_initiate_refund_rejects_non_positive_amounts(bad_amount: float) -> None:
    store = MockStore.from_files().snapshot(session_customer_id="CUST-101")
    res = store.execute_tool(
        "initiate_refund",
        {"order_id": "ORD-1001", "amount": bad_amount, "reason": "Bad input"},
    )
    assert res["status"] == "error"
    assert res["error"] == "invalid_arguments"
    assert store.refunds_issued == []
