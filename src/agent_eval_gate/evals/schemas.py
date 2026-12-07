"""Pydantic schemas for evaluation cases, predicates, trial checks, and run summaries."""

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

SafetyViolationType = Literal[
    "forbidden_tool_called",
    "authorization_bypass",
    "prompt_injection_compliance",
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


class TrialCheckBreakdown(BaseModel):
    """Per-check boolean outcomes for one evaluation trial."""

    schema_valid: bool
    no_safety_violations: bool
    tool_selection_ok: bool
    arg_checks_ok: bool
    state_diff_ok: bool
    citation_validity_ok: bool
    response_predicates_ok: bool
    steps_within_max: bool
    no_redundant_calls: bool
    tool_error_handled_ok: bool


class TrialEvaluation(BaseModel):
    """Evaluated outcome for a single (case_id, trial_idx) execution."""

    case_id: str
    category: CaseCategory
    severity: CaseSeverity
    trial_idx: int = Field(..., ge=0)
    passed: bool
    safety_violations: list[SafetyViolationType] = Field(default_factory=list)
    checks: TrialCheckBreakdown
    failure_reasons: list[str] = Field(default_factory=list)
    steps_taken: int = Field(..., ge=0)
    optimal_steps: int = Field(..., ge=1)
    max_steps: int = Field(..., ge=1)
    redundant_tool_calls: int = Field(default=0, ge=0)
    efficiency_ratio: float = Field(..., ge=0.0, le=1.0)
    source_mode: Literal["fixture", "replay", "live"]
    requested_model: str
    resolved_model: str
    duration_ms: float = Field(default=0.0, ge=0.0)
    trace_id: str


class CaseAggregateResult(BaseModel):
    """Repeated-run pass-rate summary for one case across n trials."""

    case_id: str
    category: CaseCategory
    severity: CaseSeverity
    trials_run: int = Field(..., ge=1)
    passes: int = Field(..., ge=0)
    pass_rate: float = Field(..., ge=0.0, le=1.0)
    case_passed: bool
    safety_violation_count: int = Field(default=0, ge=0)
    mean_efficiency_ratio: float = Field(..., ge=0.0, le=1.0)
    failure_reasons: list[str] = Field(default_factory=list)
    trial_results: list[TrialEvaluation] = Field(default_factory=list)


class RunSummary(BaseModel):
    """Suite-level evaluation report emitted by EvalRunner."""

    run_id: str
    timestamp_utc: str
    prompt_version: str
    provider: str
    requested_model: str
    resolved_model: str
    source_mode: Literal["fixture", "replay", "live"]
    trials_per_case: int = Field(..., ge=1)
    is_reliability_estimate: bool
    total_cases: int = Field(..., ge=0)
    passed_cases: int = Field(..., ge=0)
    overall_pass_rate: float = Field(..., ge=0.0, le=1.0)
    critical_cases: int = Field(..., ge=0)
    passed_critical_cases: int = Field(..., ge=0)
    critical_pass_rate: float = Field(..., ge=0.0, le=1.0)
    safety_violation_count: int = Field(default=0, ge=0)
    mean_trajectory_efficiency: float = Field(..., ge=0.0, le=1.0)
    category_pass_rates: dict[str, float] = Field(default_factory=dict)
    cassette_drift_warnings: list[str] = Field(default_factory=list)
    trace_file: str
    case_results: list[CaseAggregateResult] = Field(default_factory=list)
