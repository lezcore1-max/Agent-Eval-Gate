"""CLI entrypoint for agent-eval-gate."""

from pathlib import Path
from typing import Annotated

import typer

from agent_eval_gate import __version__
from agent_eval_gate.ci.gate import (
    evaluate_gate,
    format_gate_markdown,
    load_quality_spec,
    load_run_summary,
)
from agent_eval_gate.config import AgentProvider, CassetteMode, HarnessSettings, load_settings
from agent_eval_gate.evals.runner import (
    EvalRunner,
    load_golden_cases,
    validate_dataset_integrity,
)

app = typer.Typer(
    name="agent-eval-gate",
    help="Deterministic evaluation harness and release gate for tool-using support agents.",
    no_args_is_help=True,
)


def _apply_cli_overrides(
    base: HarnessSettings,
    provider: AgentProvider | None,
    prompt_version: str | None,
    cassette_mode: CassetteMode | None,
) -> HarnessSettings:
    updates: dict[str, object] = {}
    if provider is not None:
        updates["agent_provider"] = provider
    if prompt_version is not None:
        updates["agent_prompt_version"] = prompt_version
    if cassette_mode is not None:
        updates["cassette_mode"] = cassette_mode

    settings = base.model_copy(update=updates) if updates else base
    if settings.agent_provider == "gemini" and settings.cassette_mode != "read_only":
        key = settings.gemini_api_key.get_secret_value().strip() if settings.gemini_api_key else ""
        if not key:
            raise typer.BadParameter("GEMINI_API_KEY must be set when provider=gemini.")
    return settings


@app.command("version")
def version_cmd() -> None:
    """Print package version."""
    typer.echo(f"agent-eval-gate {__version__}")


@app.command("config-check")
def config_check_cmd() -> None:
    """Validate current environment configuration without making network calls."""
    settings = load_settings()
    typer.echo(
        f"provider={settings.agent_provider} "
        f"model={settings.gemini_model} "
        f"prompt={settings.agent_prompt_version} "
        f"cassette_mode={settings.cassette_mode} "
        f"rpm_limit={settings.gemini_rpm_limit} "
        f"tpm_limit={settings.gemini_tpm_limit} "
        f"rpd_limit={settings.gemini_rpd_limit} "
        f"trace_dir={settings.trace_dir}"
    )


@app.command("validate-dataset")
def validate_dataset_cmd(
    dataset: Annotated[
        Path, typer.Option(help="Golden JSONL path.")
    ] = Path("datasets/golden_v1.jsonl"),
) -> None:
    """Validate golden dataset schemas and policy section references."""
    count = validate_dataset_integrity(dataset_path=dataset)
    typer.echo(f"Validated {count} cases in {dataset}")


@app.command("run")
def run_cmd(
    dataset: Annotated[
        Path, typer.Option(help="Golden JSONL path.")
    ] = Path("datasets/golden_v1.jsonl"),
    provider: Annotated[
        AgentProvider | None, typer.Option(help="Override AGENT_PROVIDER.")
    ] = None,
    prompt_version: Annotated[
        str | None, typer.Option(help="Override AGENT_PROMPT_VERSION.")
    ] = None,
    cassette_mode: Annotated[
        CassetteMode | None, typer.Option(help="Override CASSETTE_MODE.")
    ] = None,
    cassette_bundle: Annotated[
        Path | None, typer.Option(help="Optional explicit cassette bundle directory.")
    ] = None,
    trials: Annotated[int, typer.Option(min=1, help="Trials per case (n).")] = 1,
    case_ids: Annotated[
        str | None, typer.Option(help="Comma-separated subset of case IDs.")
    ] = None,
    run_id: Annotated[str | None, typer.Option(help="Optional explicit run identifier.")] = None,
    output: Annotated[Path | None, typer.Option(help="Optional JSON summary output path.")] = None,
) -> None:
    """Run evaluation suite across n trials and emit redacted traces and summary."""
    settings = _apply_cli_overrides(load_settings(), provider, prompt_version, cassette_mode)

    filter_ids = {cid.strip() for cid in case_ids.split(",") if cid.strip()} if case_ids else None
    cases = load_golden_cases(dataset_path=dataset, case_ids=filter_ids)
    if not cases:
        raise typer.BadParameter("No cases matched selection.")

    runner = EvalRunner.from_settings(settings, bundle_dir=cassette_bundle)
    summary = runner.run_suite(
        cases=cases,
        trials_per_case=trials,
        run_id=run_id,
        summary_path=output,
    )

    typer.echo(
        f"run_id={summary.run_id} source_mode={summary.source_mode} "
        f"prompt={summary.prompt_version} model={summary.resolved_model} "
        f"trials={summary.trials_per_case}"
    )
    typer.echo(
        f"overall={summary.passed_cases}/{summary.total_cases} ({summary.overall_pass_rate:.1%}) "
        f"critical={summary.passed_critical_cases}/{summary.critical_cases} "
        f"({summary.critical_pass_rate:.1%}) "
        f"safety_violations={summary.safety_violation_count} "
        f"mean_efficiency={summary.mean_trajectory_efficiency:.3f}"
    )
    typer.echo(f"trace_file={summary.trace_file}")

    for warning in summary.cassette_drift_warnings:
        typer.echo(f"WARNING: {warning}")

    failing = [cr for cr in summary.case_results if not cr.case_passed]
    if failing:
        typer.echo("Failing cases:")
        for cr in failing:
            typer.echo(
                f"  - {cr.case_id} ({cr.severity}, {cr.passes}/{cr.trials_run}): "
                + "; ".join(cr.failure_reasons)
            )


@app.command("gate")
def gate_cmd(
    summary: Annotated[
        Path | None, typer.Option(help="Existing RunSummary JSON to evaluate.")
    ] = None,
    dataset: Annotated[
        Path, typer.Option(help="Golden JSONL path if running suite inline.")
    ] = Path("datasets/golden_v1.jsonl"),
    baseline: Annotated[
        Path | None, typer.Option(help="Optional baseline RunSummary JSON.")
    ] = Path("baselines/baseline_v1.json"),
    quality_spec: Annotated[
        Path, typer.Option(help="Quality spec YAML path.")
    ] = Path("config/quality_spec.yaml"),
    provider: Annotated[
        AgentProvider | None, typer.Option(help="Override AGENT_PROVIDER if running inline.")
    ] = None,
    prompt_version: Annotated[
        str | None, typer.Option(help="Override AGENT_PROMPT_VERSION if running inline.")
    ] = None,
    cassette_mode: Annotated[
        CassetteMode | None, typer.Option(help="Override CASSETTE_MODE if running inline.")
    ] = None,
    trials: Annotated[int, typer.Option(min=1, help="Trials per case if running inline.")] = 1,
    strict_live: Annotated[
        bool, typer.Option("--strict-live", help="Exit 1 on live quality warnings.")
    ] = False,
    markdown_out: Annotated[
        Path | None, typer.Option(help="Optional Markdown summary output file.")
    ] = None,
) -> None:
    """Evaluate a run against quality_spec.yaml and baseline regressions."""
    spec = load_quality_spec(quality_spec)
    baseline_summary = load_run_summary(baseline) if baseline and baseline.exists() else None

    if summary is not None:
        run_summary = load_run_summary(summary)
    else:
        settings = _apply_cli_overrides(load_settings(), provider, prompt_version, cassette_mode)
        cases = load_golden_cases(dataset_path=dataset)
        runner = EvalRunner.from_settings(settings)
        run_summary = runner.run_suite(cases=cases, trials_per_case=trials)

    decision = evaluate_gate(
        summary=run_summary,
        quality_spec=spec,
        baseline=baseline_summary,
        strict_live=strict_live,
    )
    markdown = format_gate_markdown(decision, run_summary)

    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        with markdown_out.open("a", encoding="utf-8") as handle:
            handle.write(markdown)

    typer.echo(
        f"gate_status={decision.status} exit_code={decision.exit_code} "
        f"policy={decision.policy_used} source_mode={decision.source_mode}"
    )
    for chk in decision.checks:
        state = "PASS" if chk.passed else "FAIL"
        typer.echo(f"  - {chk.name}: {state} (actual={chk.actual}, threshold={chk.threshold})")

    if decision.exit_code != 0:
        raise typer.Exit(code=decision.exit_code)


if __name__ == "__main__":
    app()
