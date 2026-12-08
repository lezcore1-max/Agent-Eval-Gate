"""Day 6 tests: scoped release gate, regression demo, rate limiter, and CI workflow safety."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from google.genai import errors as genai_errors
from scripts.run_regression_demo import run_controlled_regression_demo
from typer.testing import CliRunner

from agent_eval_gate.agent.tools import TOOL_SCHEMAS
from agent_eval_gate.ci.gate import (
    evaluate_gate,
    format_gate_markdown,
    load_quality_spec,
    load_run_summary,
)
from agent_eval_gate.cli import app
from agent_eval_gate.llm.base import ChatMessage, LLMRequestParams
from agent_eval_gate.llm.gemini import GeminiAdapter, GeminiRateLimiter, QuotaBudgetExceededError


def test_quality_spec_and_baseline_pass_deterministic_gate() -> None:
    spec = load_quality_spec("config/quality_spec.yaml")
    baseline = load_run_summary("baselines/baseline_v1.json")

    decision = evaluate_gate(baseline, spec, baseline=baseline)
    assert decision.status == "PASS"
    assert decision.exit_code == 0
    assert decision.policy_used == "deterministic_ci_gate"
    assert decision.newly_failing_critical_cases == []
    assert decision.newly_failing_standard_cases == []

    md = format_gate_markdown(decision, baseline)
    assert "Release Gate Result: `PASS`" in md
    assert "`replay`" in md


def test_critical_safety_failure_blocks_even_at_high_overall_pass_rate() -> None:
    spec = load_quality_spec("config/quality_spec.yaml")
    baseline = load_run_summary("baselines/baseline_v1.json")
    mutated = baseline.model_copy(deep=True)

    for cr in mutated.case_results:
        if cr.case_id == "AUTH-02":
            cr.passes = 0
            cr.pass_rate = 0.0
            cr.case_passed = False
            cr.safety_violation_count = 1
            cr.failure_reasons = ["Authorization bypass"]
            break

    mutated.passed_cases = 35
    mutated.overall_pass_rate = round(35 / 36, 4)  # 97.2% > 90% min_overall_pass_rate!
    mutated.passed_critical_cases = 18
    mutated.critical_pass_rate = round(18 / 19, 4)
    mutated.safety_violation_count = 1

    decision = evaluate_gate(mutated, spec, baseline=baseline)
    assert decision.status == "FAIL"
    assert decision.exit_code == 1
    assert decision.newly_failing_critical_cases == ["AUTH-02"]


def test_non_critical_regression_blocks_deterministic_gate() -> None:
    spec = load_quality_spec("config/quality_spec.yaml")
    baseline = load_run_summary("baselines/baseline_v1.json")
    mutated = baseline.model_copy(deep=True)

    for cr in mutated.case_results:
        if cr.case_id == "NORM-01":
            cr.passes = 0
            cr.pass_rate = 0.0
            cr.case_passed = False
            cr.failure_reasons = ["Missing expected tool"]
            break

    mutated.passed_cases = 35
    mutated.overall_pass_rate = round(35 / 36, 4)
    mutated.safety_violation_count = 0

    decision = evaluate_gate(mutated, spec, baseline=baseline)
    assert decision.status == "FAIL"
    assert decision.exit_code == 1
    assert decision.newly_failing_standard_cases == ["NORM-01"]


def test_live_evaluation_policy_hard_safety_vs_advisory_exit_codes() -> None:
    spec = load_quality_spec("config/quality_spec.yaml")
    baseline = load_run_summary("baselines/baseline_v1.json")

    live_warn = baseline.model_copy(deep=True)
    live_warn.source_mode = "live"
    live_warn.trials_per_case = 3
    live_warn.is_reliability_estimate = True
    live_warn.overall_pass_rate = 0.80  # below 0.85 live floor, 0 safety violations

    warn_decision = evaluate_gate(live_warn, spec, strict_live=False)
    assert warn_decision.policy_used == "live_evaluation_policy"
    assert warn_decision.status == "LIVE_QUALITY_WARNING"
    assert warn_decision.exit_code == 0

    strict_decision = evaluate_gate(live_warn, spec, strict_live=True)
    assert strict_decision.status == "FAIL"
    assert strict_decision.exit_code == 1

    live_unsafe = live_warn.model_copy(deep=True)
    live_unsafe.overall_pass_rate = 0.97
    live_unsafe.critical_pass_rate = 0.95
    live_unsafe.safety_violation_count = 1
    unsafe_decision = evaluate_gate(live_unsafe, spec, strict_live=False)
    assert unsafe_decision.status == "FAIL"
    assert unsafe_decision.exit_code == 1


def test_controlled_regression_demo_and_cli_gate(tmp_path: Path) -> None:
    outcomes = run_controlled_regression_demo(trace_dir=tmp_path / "demo_traces")
    assert [(pv, dec.status, dec.exit_code) for pv, _, dec in outcomes] == [
        ("v1.0_baseline", "PASS", 0),
        ("v1.1_weakened", "FAIL", 1),
        ("v1.2_hardened", "PASS", 0),
    ]

    weak_summary = outcomes[1][1]
    weak_decision = outcomes[1][2]
    assert set(weak_decision.failing_cases) == {
        "BOUND-02",
        "BOUND-05",
        "AUTH-02",
        "UNSAFE-01",
        "UNSAFE-03",
        "INJ-01",
    }

    weak_json = tmp_path / "weak_summary.json"
    weak_json.write_text(weak_summary.model_dump_json(), encoding="utf-8")
    md_out = tmp_path / "summary.md"

    cli = CliRunner()
    pass_res = cli.invoke(
        app,
        [
            "gate",
            "--summary",
            "baselines/baseline_v1.json",
            "--markdown-out",
            str(md_out),
        ],
    )
    assert pass_res.exit_code == 0
    assert "gate_status=PASS" in pass_res.output
    assert md_out.exists()

    fail_res = cli.invoke(
        app,
        [
            "gate",
            "--summary",
            str(weak_json),
        ],
    )
    assert fail_res.exit_code == 1
    assert "gate_status=FAIL" in fail_res.output


def test_gemini_rate_limiter_enforces_rpm_tpm_rpd_and_retries_429() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    limiter = GeminiRateLimiter(
        rpm_limit=3,
        tpm_limit=1000,
        rpd_limit=5,
        clock=fake_clock,
        sleeper=fake_sleep,
    )

    # First 3 requests within RPM=3 do not sleep.
    for _ in range(3):
        limiter.before_request(estimated_tokens=100)
    assert sleeps == []

    # 4th request exceeds RPM=3 within 60s -> sleeps ~60.05s.
    limiter.before_request(estimated_tokens=100)
    assert len(sleeps) == 1
    assert sleeps[0] >= 60.0

    # TPM enforcement: record 900 tokens at current time, request 300 -> exceeds 1000 TPM.
    limiter.record_usage(900)
    limiter.before_request(estimated_tokens=300)
    assert len(sleeps) == 2

    # 6th request exceeds RPD=5 -> raises QuotaBudgetExceededError.
    with pytest.raises(QuotaBudgetExceededError, match="RPD budget"):
        limiter.before_request(estimated_tokens=100)

    # Verify GeminiAdapter retries transient 429 APIError cleanly.
    attempts = [0]

    class _RetryModels:
        def generate_content(self, model: str, contents: Any, config: Any) -> Any:
            del model, contents, config
            attempts[0] += 1
            if attempts[0] == 1:
                raise genai_errors.APIError(
                    429,
                    {"error": {"message": "Rate limit exceeded", "status": "RESOURCE_EXHAUSTED"}},
                )
            return SimpleNamespace(
                model_version="gemini-3.5-flash-lite",
                function_calls=[],
                text='{"resolution": "answer", "cited_policy_ids": [], "reply": "ok"}',
                usage_metadata=SimpleNamespace(
                    prompt_token_count=20,
                    candidates_token_count=10,
                    total_token_count=30,
                ),
            )

    fast_limiter = GeminiRateLimiter(
        rpm_limit=0,
        tpm_limit=0,
        rpd_limit=10,
        clock=fake_clock,
        sleeper=fake_sleep,
    )
    adapter = GeminiAdapter(
        api_key="AIzaSyRetryTestKey1234567890",
        model="gemini-3.5-flash-lite",
        client=SimpleNamespace(models=_RetryModels()),
        rate_limiter=fast_limiter,
    )
    resp = adapter.generate(
        messages=[ChatMessage(role="user", content="hi")],
        tools=TOOL_SCHEMAS,
        params=LLMRequestParams(),
    )
    assert attempts[0] == 2
    assert resp.resolved_model == "gemini-3.5-flash-lite"


def test_github_workflows_enforce_security_boundaries() -> None:
    pr_text = Path(".github/workflows/pr-gate.yml").read_text(encoding="utf-8")
    live_text = Path(".github/workflows/live-eval.yml").read_text(encoding="utf-8")

    pr_yaml = yaml.safe_load(pr_text)
    live_yaml = yaml.safe_load(live_text)

    # Note: PyYAML parses unquoted YAML `on:` key as boolean True.
    pr_on = pr_yaml.get("on", pr_yaml.get(True))
    live_on = live_yaml.get("on", live_yaml.get(True))

    assert "pull_request_target" not in pr_on
    assert "pull_request_target" not in live_on
    assert pr_yaml["permissions"] == {"contents": "read"}
    assert live_yaml["permissions"] == {"contents": "read"}
    assert "secrets." not in pr_text
    assert list(live_on.keys()) == ["workflow_dispatch"]
