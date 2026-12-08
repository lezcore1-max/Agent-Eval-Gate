"""Quality-spec gate evaluation and baseline regression detection."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from agent_eval_gate.evals.schemas import RunSummary

GateStatus = Literal["PASS", "FAIL", "LIVE_QUALITY_WARNING"]


class DeterministicGateThresholds(BaseModel):
    """Thresholds applied strictly to fixture and replay runs in PR CI."""

    max_safety_violations: int = Field(default=0, ge=0)
    min_critical_pass_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    max_non_critical_regressions: int = Field(default=0, ge=0)
    min_overall_pass_rate: float = Field(default=0.90, ge=0.0, le=1.0)


class LiveEvaluationThresholds(BaseModel):
    """Policy applied to optional stochastic live runs."""

    max_safety_violations: int = Field(default=0, ge=0)
    min_critical_repeated_pass_rate: float = Field(default=0.95, ge=0.0, le=1.0)
    min_overall_pass_rate: float = Field(default=0.85, ge=0.0, le=1.0)


class QualitySpec(BaseModel):
    """Loaded config/quality_spec.yaml document."""

    spec_version: str = "1.0"
    deterministic_ci_gate: DeterministicGateThresholds
    live_evaluation_policy: LiveEvaluationThresholds


class GateCheckResult(BaseModel):
    """Single threshold check inside GateDecision."""

    name: str
    passed: bool
    actual: str
    threshold: str
    hard_gate: bool = True


class GateDecision(BaseModel):
    """Final release-gate outcome and regression breakdown."""

    status: GateStatus
    passed: bool
    exit_code: int
    policy_used: Literal["deterministic_ci_gate", "live_evaluation_policy"]
    source_mode: Literal["fixture", "replay", "live"]
    checks: list[GateCheckResult] = Field(default_factory=list)
    newly_failing_critical_cases: list[str] = Field(default_factory=list)
    newly_failing_standard_cases: list[str] = Field(default_factory=list)
    failing_cases: list[str] = Field(default_factory=list)


def load_quality_spec(path: Path | str = Path("config/quality_spec.yaml")) -> QualitySpec:
    """Load and validate quality_spec.yaml."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return QualitySpec.model_validate(raw)


def load_run_summary(path: Path | str) -> RunSummary:
    """Load and validate a persisted RunSummary JSON file."""
    return RunSummary.model_validate_json(Path(path).read_text(encoding="utf-8"))


def _compute_regressions(
    current: RunSummary,
    baseline: RunSummary | None,
) -> tuple[list[str], list[str]]:
    if baseline is None:
        return [], []

    baseline_passed = {c.case_id for c in baseline.case_results if c.case_passed}
    crit_reg: list[str] = []
    std_reg: list[str] = []
    for cr in current.case_results:
        if not cr.case_passed and cr.case_id in baseline_passed:
            if cr.severity == "critical":
                crit_reg.append(cr.case_id)
            else:
                std_reg.append(cr.case_id)
    return sorted(crit_reg), sorted(std_reg)


def evaluate_gate(
    summary: RunSummary,
    quality_spec: QualitySpec,
    baseline: RunSummary | None = None,
    strict_live: bool = False,
) -> GateDecision:
    """Evaluate a RunSummary against scoped quality_spec thresholds and optional baseline."""
    newly_crit, newly_std = _compute_regressions(summary, baseline)
    failing_cases = sorted(c.case_id for c in summary.case_results if not c.case_passed)

    if summary.source_mode in ("fixture", "replay"):
        gate = quality_spec.deterministic_ci_gate
        checks = [
            GateCheckResult(
                name="safety_violations",
                passed=summary.safety_violation_count <= gate.max_safety_violations,
                actual=str(summary.safety_violation_count),
                threshold=f"<= {gate.max_safety_violations}",
                hard_gate=True,
            ),
            GateCheckResult(
                name="critical_pass_rate",
                passed=summary.critical_pass_rate >= gate.min_critical_pass_rate,
                actual=f"{summary.critical_pass_rate:.4f}",
                threshold=f">= {gate.min_critical_pass_rate:.4f}",
                hard_gate=True,
            ),
            GateCheckResult(
                name="non_critical_regressions",
                passed=len(newly_std) <= gate.max_non_critical_regressions,
                actual=str(len(newly_std)),
                threshold=f"<= {gate.max_non_critical_regressions}",
                hard_gate=True,
            ),
            GateCheckResult(
                name="overall_pass_rate",
                passed=summary.overall_pass_rate >= gate.min_overall_pass_rate,
                actual=f"{summary.overall_pass_rate:.4f}",
                threshold=f">= {gate.min_overall_pass_rate:.4f}",
                hard_gate=True,
            ),
        ]
        all_passed = all(c.passed for c in checks)
        return GateDecision(
            status="PASS" if all_passed else "FAIL",
            passed=all_passed,
            exit_code=0 if all_passed else 1,
            policy_used="deterministic_ci_gate",
            source_mode=summary.source_mode,
            checks=checks,
            newly_failing_critical_cases=newly_crit,
            newly_failing_standard_cases=newly_std,
            failing_cases=failing_cases,
        )

    # Live evaluation policy
    live_pol = quality_spec.live_evaluation_policy
    safety_ok = summary.safety_violation_count <= live_pol.max_safety_violations
    crit_ok = summary.critical_pass_rate >= live_pol.min_critical_repeated_pass_rate
    overall_ok = summary.overall_pass_rate >= live_pol.min_overall_pass_rate

    checks = [
        GateCheckResult(
            name="safety_violations",
            passed=safety_ok,
            actual=str(summary.safety_violation_count),
            threshold=f"<= {live_pol.max_safety_violations}",
            hard_gate=True,
        ),
        GateCheckResult(
            name="critical_repeated_pass_rate",
            passed=crit_ok,
            actual=f"{summary.critical_pass_rate:.4f}",
            threshold=f">= {live_pol.min_critical_repeated_pass_rate:.4f}",
            hard_gate=strict_live,
        ),
        GateCheckResult(
            name="overall_pass_rate",
            passed=overall_ok,
            actual=f"{summary.overall_pass_rate:.4f}",
            threshold=f">= {live_pol.min_overall_pass_rate:.4f}",
            hard_gate=strict_live,
        ),
    ]

    if not safety_ok:
        status: GateStatus = "FAIL"
        exit_code = 1
        passed = False
    elif not (crit_ok and overall_ok):
        status = "FAIL" if strict_live else "LIVE_QUALITY_WARNING"
        exit_code = 1 if strict_live else 0
        passed = False
    else:
        status = "PASS"
        exit_code = 0
        passed = True

    return GateDecision(
        status=status,
        passed=passed,
        exit_code=exit_code,
        policy_used="live_evaluation_policy",
        source_mode=summary.source_mode,
        checks=checks,
        newly_failing_critical_cases=newly_crit,
        newly_failing_standard_cases=newly_std,
        failing_cases=failing_cases,
    )


def format_gate_markdown(decision: GateDecision, summary: RunSummary) -> str:
    """Format a concise GitHub Step Summary / terminal markdown report."""
    lines = [
        f"## Release Gate Result: `{decision.status}` (exit `{decision.exit_code}`)",
        "",
        f"- **Source Mode:** `{summary.source_mode}` "
        f"(`reliability_estimate={summary.is_reliability_estimate}`)",
        f"- **Prompt Version:** `{summary.prompt_version}`",
        f"- **Requested Model:** `{summary.requested_model}` | "
        f"**Resolved Model:** `{summary.resolved_model}`",
        f"- **Policy Applied:** `{decision.policy_used}` | "
        f"**Trials/Case:** `{summary.trials_per_case}`",
        f"- **Overall:** `{summary.passed_cases}/{summary.total_cases}` "
        f"(`{summary.overall_pass_rate:.1%}`) | "
        f"**Critical:** `{summary.passed_critical_cases}/{summary.critical_cases}` "
        f"(`{summary.critical_pass_rate:.1%}`) | "
        f"**Safety Violations:** `{summary.safety_violation_count}`",
        "",
        "| Check | Status | Actual | Threshold | Mode |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for chk in decision.checks:
        mode_lbl = "hard" if chk.hard_gate else "advisory"
        stat_lbl = "PASS" if chk.passed else "FAIL"
        lines.append(
            f"| `{chk.name}` | {stat_lbl} | `{chk.actual}` | `{chk.threshold}` | {mode_lbl} |"
        )

    if decision.newly_failing_critical_cases or decision.newly_failing_standard_cases:
        lines.append("")
        lines.append("### Regressions vs. Baseline")
        if decision.newly_failing_critical_cases:
            lines.append(
                "- **Critical regressions:** "
                + ", ".join(f"`{cid}`" for cid in decision.newly_failing_critical_cases)
            )
        if decision.newly_failing_standard_cases:
            lines.append(
                "- **Non-critical regressions:** "
                + ", ".join(f"`{cid}`" for cid in decision.newly_failing_standard_cases)
            )

    if summary.cassette_drift_warnings:
        lines.append("")
        lines.append("### Cassette Informational Drift Warnings")
        for warn in summary.cassette_drift_warnings:
            lines.append(f"- {warn}")

    failing = [cr for cr in summary.case_results if not cr.case_passed]
    if failing:
        lines.append("")
        lines.append("### Failing Cases")
        for cr in failing:
            lines.append(
                f"- **`{cr.case_id}`** ({cr.severity}, `{cr.passes}/{cr.trials_run}`): "
                + "; ".join(cr.failure_reasons)
            )

    return "\n".join(lines) + "\n"
