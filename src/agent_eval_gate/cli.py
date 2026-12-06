"""CLI entrypoint for agent-eval-gate."""

import typer

from agent_eval_gate import __version__
from agent_eval_gate.config import load_settings

app = typer.Typer(
    name="agent-eval-gate",
    help="Deterministic evaluation harness and release gate for tool-using support agents.",
    no_args_is_help=True,
)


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
        f"prompt={settings.agent_prompt_version} "
        f"cassette_mode={settings.cassette_mode} "
        f"trace_dir={settings.trace_dir}"
    )


if __name__ == "__main__":
    app()
