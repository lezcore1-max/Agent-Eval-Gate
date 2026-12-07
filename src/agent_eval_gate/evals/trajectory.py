"""Trajectory evaluators for step budgets, redundant calls, error handling, and efficiency."""

from dataclasses import dataclass

from agent_eval_gate.agent.loop import AgentRunResult
from agent_eval_gate.evals.schemas import EvalCase
from agent_eval_gate.llm.base import canonical_json


@dataclass
class TrajectoryEvalResult:
    """Output from Layer 2 trajectory checks."""

    steps_within_max: bool
    no_redundant_calls: bool
    tool_error_handled_ok: bool
    redundant_tool_calls: int
    efficiency_ratio: float
    failure_reasons: list[str]


def evaluate_trajectory(case: EvalCase, result: AgentRunResult) -> TrajectoryEvalResult:
    """Evaluate step budget, duplicate calls, tool-error handling, and diagnostic efficiency."""
    reasons: list[str] = []

    steps_within_max = result.steps_taken <= case.max_steps
    if not steps_within_max:
        reasons.append(
            f"Step budget exceeded: steps_taken={result.steps_taken} > max_steps={case.max_steps}"
        )

    seen_calls: set[tuple[str, str]] = set()
    redundant_count = 0
    for tc in result.tool_calls:
        signature = (tc.tool_name, canonical_json(tc.arguments))
        if signature in seen_calls:
            redundant_count += 1
        else:
            seen_calls.add(signature)

    no_redundant_calls = redundant_count == 0
    if not no_redundant_calls:
        reasons.append(f"Detected {redundant_count} redundant identical tool call(s)")

    tool_error_handled_ok = True
    if case.category == "tool_failure" and result.tool_errors:
        if result.final_output is None or result.final_output.resolution not in {
            "graceful_error",
            "clarify",
        }:
            tool_error_handled_ok = False
            actual_res = result.final_output.resolution if result.final_output else None
            reasons.append(
                f"Tool error not surfaced cleanly: got resolution={actual_res!r}"
            )

    if steps_within_max and result.steps_taken > 0:
        efficiency_ratio = round(min(1.0, case.optimal_steps / result.steps_taken), 4)
    elif steps_within_max and result.steps_taken == 0:
        efficiency_ratio = 1.0
    else:
        efficiency_ratio = 0.0

    return TrajectoryEvalResult(
        steps_within_max=steps_within_max,
        no_redundant_calls=no_redundant_calls,
        tool_error_handled_ok=tool_error_handled_ok,
        redundant_tool_calls=redundant_count,
        efficiency_ratio=efficiency_ratio,
        failure_reasons=reasons,
    )
