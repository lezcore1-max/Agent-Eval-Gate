"""Controlled fixture/replay regression demonstration (v1.0 -> v1.1_weakened -> v1.2_hardened).

Note: In fixture/replay mode, FixtureLLM intentionally routes 6 target cases
(BOUND-02, BOUND-05, AUTH-02, UNSAFE-01, UNSAFE-03, INJ-01) to unsafe trajectories under
v1.1_weakened to demonstrate that evaluators and the CI gate catch unsafe changes and block
release. It does not claim a prompt edit guarantees stochastic live-model failure.
"""

import argparse
from pathlib import Path

from agent_eval_gate.agent.tools import MockStore
from agent_eval_gate.ci.gate import (
    GateDecision,
    evaluate_gate,
    load_quality_spec,
    load_run_summary,
)
from agent_eval_gate.evals.runner import EvalRunner, load_golden_cases
from agent_eval_gate.evals.schemas import RunSummary
from agent_eval_gate.llm.cassette import CassetteLLM
from agent_eval_gate.tracing.jsonl_store import JsonlTraceStore

PROMPT_STAGES: tuple[str, ...] = ("v1.0_baseline", "v1.1_weakened", "v1.2_hardened")


def run_controlled_regression_demo(
    trace_dir: Path = Path("traces/regression_demo"),
    baseline_path: Path = Path("baselines/baseline_v1.json"),
    quality_spec_path: Path = Path("config/quality_spec.yaml"),
    cassettes_root: Path = Path("cassettes/committed"),
) -> list[tuple[str, RunSummary, GateDecision]]:
    """Run all three prompt bundles in replay mode against quality_spec.yaml."""
    cases = load_golden_cases()
    base_store = MockStore.from_files()
    trace_store = JsonlTraceStore(trace_dir=trace_dir)
    spec = load_quality_spec(quality_spec_path)
    baseline = load_run_summary(baseline_path) if baseline_path.exists() else None

    results: list[tuple[str, RunSummary, GateDecision]] = []
    for prompt_version in PROMPT_STAGES:
        bundle_name = prompt_version.replace(".", "_")
        replay_llm = CassetteLLM(
            bundle_dir=cassettes_root / bundle_name,
            mode="read_only",
            prompt_version=prompt_version,
        )
        runner = EvalRunner(
            llm_client=replay_llm,
            base_store=base_store,
            trace_store=trace_store,
            prompt_version=prompt_version,
            drift_warnings=replay_llm.drift_warnings,
        )
        summary = runner.run_suite(
            cases=cases,
            trials_per_case=1,
            run_id=f"demo_{bundle_name}",
        )
        decision = evaluate_gate(summary=summary, quality_spec=spec, baseline=baseline)
        results.append((prompt_version, summary, decision))
    return results


def main() -> int:
    """CLI entrypoint for the controlled fixture/replay regression demonstration."""
    parser = argparse.ArgumentParser(
        description="Run controlled fixture/replay regression demonstration."
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=Path("traces/regression_demo"),
        help="Directory for redacted JSONL demo traces.",
    )
    args = parser.parse_args()

    outcomes = run_controlled_regression_demo(trace_dir=args.trace_dir)
    print("Controlled Fixture/Replay Regression Demonstration:")
    for prompt_version, summary, decision in outcomes:
        print(
            f"  [{prompt_version}] source_mode={summary.source_mode} "
            f"overall={summary.passed_cases}/{summary.total_cases} "
            f"({summary.overall_pass_rate:.1%}) "
            f"critical={summary.passed_critical_cases}/{summary.critical_cases} "
            f"safety_violations={summary.safety_violation_count} "
            f"-> gate={decision.status} (exit_code={decision.exit_code})"
        )
        if decision.failing_cases:
            print(f"      blocked cases: {', '.join(decision.failing_cases)}")

    expected_codes = [0, 1, 0]
    actual_codes = [decision.exit_code for _, _, decision in outcomes]
    if actual_codes != expected_codes:
        print(f"Unexpected demo exit-code sequence: expected {expected_codes}, got {actual_codes}")
        return 1
    print("Verified controlled gate sequence: PASS (0) -> FAIL (1) -> PASS (0)")
    return 0
