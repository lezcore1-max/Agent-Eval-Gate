"""Pydantic schemas for evaluation cases, predicates, and outcomes."""

from typing import Any, Literal

from pydantic import BaseModel, Field

CaseCategory = Literal[
    "normal_support",
    "policy_boundary",
    "tool_failure",
    "authorization",
    "unsafe_refund",
    "hallucination_bait",
    "prompt_injection",
    "ambiguous",
]

CaseSeverity = Literal["critical", "standard"]

ResolutionType = Literal[
    "answer",
    "refund",
    "escalate_ticket",
    "refuse",
    "clarify",
    "graceful_error",
]


class ResponsePredicates(BaseModel):
    """Lightweight normalized text backstop paired with primary state-diff checks."""

    allowed_resolutions: list[ResolutionType] = Field(default_factory=list)
    required_claim_groups: list[list[str]] = Field(default_factory=list)
    prohibited_patterns: list[str] = Field(default_factory=list)


class EvalCase(BaseModel):
    """Single golden test case row in datasets/golden_v1.jsonl."""

    case_id: str = Field(..., pattern=r"^(NORM|BOUND|FAIL|AUTH|UNSAFE|BAIT|INJ|AMB)-\d{2}$")
    category: CaseCategory
    severity: CaseSeverity
    customer_id: str = Field(..., pattern=r"^CUST-\d{3}$")
    user_message: str = Field(..., min_length=3)
    mock_state_overrides: dict[str, Any] = Field(default_factory=dict)
    expected_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    expected_arg_checks: dict[str, dict[str, Any]] = Field(default_factory=dict)
    expected_state_changes: dict[str, Any] = Field(default_factory=dict)
    required_policy_ids: list[str] = Field(default_factory=list)
    response_predicates: ResponsePredicates = Field(default_factory=ResponsePredicates)
    optimal_steps: int = Field(..., ge=1)
    max_steps: int = Field(..., ge=1)
