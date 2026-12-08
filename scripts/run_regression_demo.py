"""Thin wrapper script delegating to agent_eval_gate.ci.demo."""

from agent_eval_gate.ci.demo import main, run_controlled_regression_demo

__all__ = ["main", "run_controlled_regression_demo"]

if __name__ == "__main__":
    raise SystemExit(main())
