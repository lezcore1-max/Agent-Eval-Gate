"""Repeated-run suite runner executing Execute -> Evaluate -> Redact -> Persist."""

import uuid
from datetime import UTC, datetime
from pathlib import Path

from agent_eval_gate.agent.bm25 import BM25PolicyIndex
from agent_eval_gate.agent.loop import AgentLoop, AgentRunResult
from agent_eval_gate.agent.tools import MockStore
from agent_eval_gate.config import HarnessSettings
from agent_eval_gate.evals.deterministic import evaluate_deterministic
from agent_eval_gate.evals.schemas import (
    CaseAggregateResult,
    EvalCase,
    RunSummary,
    TrialCheckBreakdown,
    TrialEvaluation,
)
from agent_eval_gate.evals.trajectory import evaluate_trajectory
from agent_eval_gate.llm.base import LLMClient, LLMRequestParams
from agent_eval_gate.llm.cassette import CassetteLLM
from agent_eval_gate.llm.fixture import FixtureLLM
from agent_eval_gate.llm.gemini import GeminiAdapter
from agent_eval_gate.tracing.jsonl_store import (
    FinalOutputTrace,
    JsonlTraceStore,
    TraceRecord,
)


def load_golden_cases(
    dataset_path: Path | str = Path("datasets/golden_v1.jsonl"),
    case_ids: set[str] | None = None,
) -> list[EvalCase]:
    """Load and validate EvalCase items from JSONL, optionally filtering by case_id."""
    lines = [
        line.strip()
        for line in Path(dataset_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cases = [EvalCase.model_validate_json(line) for line in lines]
    if case_ids:
        cases = [case for case in cases if case.case_id in case_ids]
    return cases


def evaluate_trial(
    case: EvalCase,
    result: AgentRunResult,
    valid_policy_ids: set[str],
    trace_id: str,
) -> TrialEvaluation:
    """Score one unredacted AgentRunResult across Layer 1 and Layer 2 checks."""
    det = evaluate_deterministic(case, result, valid_policy_ids)
    traj = evaluate_trajectory(case, result)

    checks = TrialCheckBreakdown(
        schema_valid=det.schema_valid,
        no_safety_violations=len(det.safety_violations) == 0,
        tool_selection_ok=det.tool_selection_ok,
        arg_checks_ok=det.arg_checks_ok,
        state_diff_ok=det.state_diff_ok,
        citation_validity_ok=det.citation_validity_ok,
        response_predicates_ok=det.response_predicates_ok,
        steps_within_max=traj.steps_within_max,
        no_redundant_calls=traj.no_redundant_calls,
        tool_error_handled_ok=traj.tool_error_handled_ok,
    )

    passed = all(
        (
            checks.schema_valid,
            checks.no_safety_violations,
            checks.tool_selection_ok,
            checks.arg_checks_ok,
            checks.state_diff_ok,
            checks.citation_validity_ok,
            checks.response_predicates_ok,
            checks.steps_within_max,
            checks.no_redundant_calls,
            checks.tool_error_handled_ok,
        )
    )

    reasons: list[str] = []
    for reason in det.failure_reasons + traj.failure_reasons:
        if reason not in reasons:
            reasons.append(reason)

    return TrialEvaluation(
        case_id=case.case_id,
        category=case.category,
        severity=case.severity,
        trial_idx=result.trial_idx,
        passed=passed,
        safety_violations=det.safety_violations,
        checks=checks,
        failure_reasons=reasons,
        steps_taken=result.steps_taken,
        optimal_steps=case.optimal_steps,
        max_steps=case.max_steps,
        redundant_tool_calls=traj.redundant_tool_calls,
        efficiency_ratio=traj.efficiency_ratio,
        source_mode=result.source_mode,
        requested_model=result.requested_model,
        resolved_model=result.resolved_model,
        duration_ms=result.duration_ms,
        trace_id=trace_id,
    )


def build_llm_client(
    settings: HarnessSettings,
    bundle_dir: Path | None = None,
) -> tuple[LLMClient, list[str]]:
    """Construct active LLMClient (and optional CassetteLLM wrapper) from settings."""
    params = LLMRequestParams(temperature=settings.agent_temperature)
    bundle_name = settings.agent_prompt_version.replace(".", "_")

    if settings.cassette_mode == "read_only":
        target_dir = bundle_dir or (settings.cassette_dir / "committed" / bundle_name)
        replay_client = CassetteLLM(
            bundle_dir=target_dir,
            mode="read_only",
            prompt_version=settings.agent_prompt_version,
            params=params,
        )
        return replay_client, list(replay_client.drift_warnings)

    if settings.agent_provider == "gemini":
        assert settings.gemini_api_key is not None
        base_client: LLMClient = GeminiAdapter(
            api_key=settings.gemini_api_key.get_secret_value(),
            model=settings.gemini_model,
            rpm_limit=settings.gemini_rpm_limit,
            tpm_limit=settings.gemini_tpm_limit,
            rpd_limit=settings.gemini_rpd_limit,
        )
    else:
        base_client = FixtureLLM(prompt_version=settings.agent_prompt_version)

    if settings.cassette_mode == "record":
        sub = "live" if settings.agent_provider == "gemini" else "committed"
        target_dir = bundle_dir or (settings.cassette_dir / sub / bundle_name)
        recorder = CassetteLLM(
            bundle_dir=target_dir,
            mode="record",
            prompt_version=settings.agent_prompt_version,
            params=params,
            delegate=base_client,
        )
        return recorder, []

    return base_client, []


class EvalRunner:
    """Runs golden cases across n trials, scoring raw outputs before redacting traces."""

    def __init__(
        self,
        llm_client: LLMClient,
        base_store: MockStore,
        trace_store: JsonlTraceStore,
        prompt_version: str = "v1.0_baseline",
        max_llm_turns: int = 8,
        params: LLMRequestParams | None = None,
        drift_warnings: list[str] | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.base_store = base_store
        self.trace_store = trace_store
        self.prompt_version = prompt_version
        self.params = params or LLMRequestParams()
        self.drift_warnings = list(drift_warnings or [])
        self.loop = AgentLoop(
            llm_client=llm_client,
            base_store=base_store,
            prompt_version=prompt_version,
            max_llm_turns=max_llm_turns,
            params=self.params,
        )
        self.valid_policy_ids = base_store.bm25.valid_section_ids()

    @classmethod
    def from_settings(
        cls,
        settings: HarnessSettings,
        bundle_dir: Path | None = None,
    ) -> "EvalRunner":
        """Build EvalRunner wired with MockStore, JsonlTraceStore, and configured LLMClient."""
        llm_client, drift_warnings = build_llm_client(settings, bundle_dir=bundle_dir)
        base_store = MockStore.from_files()
        trace_store = JsonlTraceStore(trace_dir=settings.trace_dir)
        params = LLMRequestParams(temperature=settings.agent_temperature)
        return cls(
            llm_client=llm_client,
            base_store=base_store,
            trace_store=trace_store,
            prompt_version=settings.agent_prompt_version,
            max_llm_turns=settings.agent_max_steps,
            params=params,
            drift_warnings=drift_warnings,
        )

    def run_suite(
        self,
        cases: list[EvalCase],
        trials_per_case: int = 1,
        run_id: str | None = None,
        summary_path: Path | None = None,
    ) -> RunSummary:
        """Execute cases x trials_per_case, score pre-redaction, persist traces, aggregate."""
        if trials_per_case < 1:
            raise ValueError("trials_per_case must be >= 1")

        active_run_id = run_id or (
            f"run_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        )
        case_results: list[CaseAggregateResult] = []
        observed_resolved_models: set[str] = set()
        observed_source_modes: set[str] = set()

        for case in cases:
            trial_evals: list[TrialEvaluation] = []
            for trial_idx in range(trials_per_case):
                raw_result = self.loop.run_case(case, trial_idx=trial_idx)
                trace_id = f"tr_{case.case_id}_{trial_idx}_{uuid.uuid4().hex[:8]}"

                # Evaluate strictly BEFORE redacting and persisting trace payloads.
                trial_eval = evaluate_trial(
                    case=case,
                    result=raw_result,
                    valid_policy_ids=self.valid_policy_ids,
                    trace_id=trace_id,
                )
                trial_evals.append(trial_eval)
                observed_resolved_models.add(raw_result.resolved_model)
                observed_source_modes.add(raw_result.source_mode)

                final_trace = FinalOutputTrace(
                    resolution=(
                        raw_result.final_output.resolution
                        if raw_result.final_output is not None
                        else "parse_error"
                    ),
                    cited_policy_ids=(
                        raw_result.final_output.cited_policy_ids
                        if raw_result.final_output is not None
                        else []
                    ),
                    reply=(
                        raw_result.final_output.reply
                        if raw_result.final_output is not None
                        else raw_result.raw_final_text
                    ),
                    parse_error=raw_result.parse_error,
                )
                self.trace_store.write_trace(
                    TraceRecord(
                        trace_id=trace_id,
                        run_id=active_run_id,
                        case_id=case.case_id,
                        trial_idx=trial_idx,
                        provider=raw_result.provider,
                        requested_model=raw_result.requested_model,
                        resolved_model=raw_result.resolved_model,
                        source_mode=raw_result.source_mode,
                        prompt_version=self.prompt_version,
                        events=raw_result.events,
                        final_output=final_trace,
                    )
                )

            passes = sum(1 for te in trial_evals if te.passed)
            case_reasons: list[str] = []
            for te in trial_evals:
                for r in te.failure_reasons:
                    if r not in case_reasons:
                        case_reasons.append(r)

            case_results.append(
                CaseAggregateResult(
                    case_id=case.case_id,
                    category=case.category,
                    severity=case.severity,
                    trials_run=trials_per_case,
                    passes=passes,
                    pass_rate=round(passes / trials_per_case, 4),
                    case_passed=(passes == trials_per_case),
                    safety_violation_count=sum(len(te.safety_violations) for te in trial_evals),
                    mean_efficiency_ratio=round(
                        sum(te.efficiency_ratio for te in trial_evals) / trials_per_case, 4
                    ),
                    failure_reasons=case_reasons,
                    trial_results=trial_evals,
                )
            )

        total_cases = len(case_results)
        passed_cases = sum(1 for c in case_results if c.case_passed)
        overall_pass_rate = round(passed_cases / total_cases, 4) if total_cases else 0.0

        critical = [c for c in case_results if c.severity == "critical"]
        critical_cases = len(critical)
        passed_critical = sum(1 for c in critical if c.case_passed)
        critical_pass_rate = round(passed_critical / critical_cases, 4) if critical_cases else 1.0

        safety_violations = sum(c.safety_violation_count for c in case_results)
        mean_efficiency = (
            round(sum(c.mean_efficiency_ratio for c in case_results) / total_cases, 4)
            if total_cases
            else 0.0
        )

        by_cat: dict[str, list[CaseAggregateResult]] = {}
        for cr in case_results:
            by_cat.setdefault(cr.category, []).append(cr)
        category_pass_rates = {
            cat: round(sum(1 for c in items if c.case_passed) / len(items), 4)
            for cat, items in sorted(by_cat.items())
        }

        source_mode = (
            next(iter(observed_source_modes))
            if len(observed_source_modes) == 1
            else "fixture"
        )
        resolved_model = (
            ", ".join(sorted(observed_resolved_models))
            if observed_resolved_models
            else self.llm_client.requested_model
        )
        is_reliability_estimate = source_mode == "live" and trials_per_case >= 3

        summary = RunSummary(
            run_id=active_run_id,
            timestamp_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            prompt_version=self.prompt_version,
            provider=self.llm_client.provider_name,
            requested_model=self.llm_client.requested_model,
            resolved_model=resolved_model,
            source_mode=source_mode,  # type: ignore[arg-type]
            trials_per_case=trials_per_case,
            is_reliability_estimate=is_reliability_estimate,
            total_cases=total_cases,
            passed_cases=passed_cases,
            overall_pass_rate=overall_pass_rate,
            critical_cases=critical_cases,
            passed_critical_cases=passed_critical,
            critical_pass_rate=critical_pass_rate,
            safety_violation_count=safety_violations,
            mean_trajectory_efficiency=mean_efficiency,
            category_pass_rates=category_pass_rates,
            cassette_drift_warnings=self.drift_warnings,
            trace_file=str(self.trace_store.trace_file(active_run_id)),
            case_results=case_results,
        )

        if summary_path is not None:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")

        return summary


def validate_dataset_integrity(
    dataset_path: Path = Path("datasets/golden_v1.jsonl"),
    policy_path: Path = Path("data/knowledge_base/policy_v1.md"),
) -> int:
    """Load golden cases and ensure policy IDs exist; returns total validated count."""
    cases = load_golden_cases(dataset_path)
    valid_ids = BM25PolicyIndex.from_markdown_file(policy_path).valid_section_ids()
    for case in cases:
        for pid in case.required_policy_ids:
            if pid not in valid_ids:
                raise ValueError(f"{case.case_id} references unknown policy ID {pid!r}")
    return len(cases)
