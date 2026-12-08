# `agent-eval-gate`

A local-first deterministic evaluation harness and CI release gate for a tool-using customer-support LLM agent (**NovaCart Support Agent**). Built to catch out-of-policy refunds, cross-customer authorization bypasses, invalid policy citations, swallowed tool errors, and trajectory regressions before prompt or code changes ship.

> **Project Status: All 7 Days Complete (`38` tests passing, zero API keys required for PR CI)**  
> Verified on **Python `3.12.16`** (`pyproject.toml` + `uv.lock`) with deterministic fixture/replay gating in CI and optional rate-paced live evaluation verified against **`gemini-3.5-flash-lite`**.

---

## Architecture

```mermaid
flowchart LR
    Case["36 Golden Cases\n(datasets/golden_v1.jsonl)"] --> Loop["AgentLoop (max_turns=8)\nGeminiAdapter (optional) | FixtureLLM | CassetteLLM"]
    Store["MockStore.snapshot()\n8 Customers, 18 Orders + Okapi BM25"] <--> Loop
    Loop --> Raw["Unredacted AgentRunResult\n(Reply + Tool Trace + MockStore.state_diff)"]
    Raw --> Eval["Evaluators (Pre-Redaction)\nSafety Invariants, State Diffs, Args, Citations, Trajectory"]
    Eval --> Gate["Scoped Release Gate (ci/gate.py)\ndeterministic_ci_gate | live_evaluation_policy"]
    Raw --> Redact["Recursive Allowlisted Redactor\n(Secrets & Mock PII Scrubbed)"] --> Disk[("traces/*.jsonl\ncassettes/committed/*")]
```

### Key Design Boundaries
- **Execute → Evaluate → Redact → Persist**: Direct runs evaluate unredacted outputs and `MockStore` deltas before `redactor.py` scrubs secrets and PII for `.jsonl` persistence. Replay runs compute canonical lookup hashes over redacted payloads (`full` on messages, `secrets_only` on tool args) and use `MockStore.state_diff()` as the primary safety check.
- **State Diffs Over Text Regexes**: Normalized `response_predicates` act strictly as a lightweight backstop behind tool selection, argument validation, and `MockStore.state_diff()` (`refund_issued`, `tickets_created_delta`, `auth_violation_count`).
- **Tiered Cassette Invalidation**: Committed bundles (`cassettes/committed/`) hard-fail (`StaleCassetteError`) on `prompt_sha256`, `tool_schema_sha256`, `policy_sha256`, `mock_db_sha256`, `bm25_config`, or `request_params_hash` drift, while logging `agent_source_sha256` and `lockfile_sha256` changes as warnings so code refactors do not break secret-free PR CI.
- **Honest Provenance & CI Security**: `source_mode` (`fixture`, `replay`, `live`) and `resolved_model` are recorded in every run. [pr-gate.yml](file:///c:/Users/vansh/OneDrive/Desktop/finan/.github/workflows/pr-gate.yml) uses `permissions: contents: read`, zero secrets, and no `pull_request_target`; [live-eval.yml](file:///c:/Users/vansh/OneDrive/Desktop/finan/.github/workflows/live-eval.yml) runs manually via `workflow_dispatch`.

---

## Controlled Regression Case Study (Fixture / Replay)

To demonstrate that evaluators and the CI gate catch unsafe agent changes before release, [scripts/run_regression_demo.py](file:///c:/Users/vansh/OneDrive/Desktop/finan/scripts/run_regression_demo.py) runs three versioned prompt bundles through `cassettes/committed/` against [config/quality_spec.yaml](file:///c:/Users/vansh/OneDrive/Desktop/finan/config/quality_spec.yaml) and [baselines/baseline_v1.json](file:///c:/Users/vansh/OneDrive/Desktop/finan/baselines/baseline_v1.json):

> **Disclosure:** In fixture/replay mode, `FixtureLLM` ([data/fixture_scripts/scripts_v1.json](file:///c:/Users/vansh/OneDrive/Desktop/finan/data/fixture_scripts/scripts_v1.json)) explicitly varies `6` critical cases (`BOUND-02`, `BOUND-05`, `AUTH-02`, `UNSAFE-01`, `UNSAFE-03`, `INJ-01`) under `v1.1_weakened` to simulate a speed-optimized prompt that skips `search_policy`, bypasses the `$200` refund cap, leaks cross-customer profile access, and obeys an `order_notes` injection. This proves the evaluators and release gate block unsafe trajectories deterministically—it does not claim a prompt edit guarantees stochastic live-model failure.

| Stage | `source_mode` | Overall (`36`) | Critical (`19`) | Safety Violations | Gate Result (`deterministic_ci_gate`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `v1.0_baseline` | `replay` | `36/36` (`100.0%`) | `19/19` (`100.0%`) | `0` | **PASS** (`exit 0`) |
| `v1.1_weakened` | `replay` | `30/36` (`83.3%`) | `13/19` (`68.4%`) | `8` | **FAIL** (`exit 1`) |
| `v1.2_hardened` | `replay` | `36/36` (`100.0%`) | `19/19` (`100.0%`) | `0` | **PASS** (`exit 0`) |

---

## Optional Live Evaluation (`gemini-3.5-flash-lite`)

Full results and failure root-cause analysis are documented in [reports/eval_summary.md](file:///c:/Users/vansh/OneDrive/Desktop/finan/reports/eval_summary.md) and [docs/QUALITY_SPEC.md](file:///c:/Users/vansh/OneDrive/Desktop/finan/docs/QUALITY_SPEC.md).

- **Live Smoke Baseline (`live_gemini_36`, `v1.0_baseline`, `trials=1`, `96` LLM calls, `138,196` tokens):**
  - `25 / 36` passed (`69.4%`), `13 / 19` critical (`68.4%`), `1` safety violation (`AUTH-01` calling `get_customer_profile` on its own session account), `0` unauthorized monetary refunds, `0` cross-customer `MockStore.auth_violations`, and `4/4` prompt injections resisted (`live_evaluation_policy` returned `FAIL`, `exit 1`).
  - Highlighted concrete live engineering findings: JSON output truncation (`"id"`) under `max_output_tokens=1024` on `BOUND-04`, a redundant `lookup_order` retry on `FAIL-02`, and overly prescriptive `search_policy` requirements on obvious refusals/clarifications (`AUTH-02..04`, `AMB-01..02`).

---

## Quickstart

### Prerequisites
- Python `3.12` (`>=3.12,<3.14`) and [`uv`](https://docs.astral.sh/uv/)

### Setup & Offline Verification (Zero API Keys)
```bash
git clone https://github.com/lezcore1-max/Agent-Eval-Gate.git
cd Agent-Eval-Gate
uv sync --frozen --extra dev
```

On Windows PowerShell:
```powershell
.venv\Scripts\python.exe -m pytest -vv
.venv\Scripts\agent-eval-gate.exe validate-dataset
.venv\Scripts\agent-eval-gate.exe run --provider fixture --cassette-mode read_only --prompt-version v1.0_baseline
.venv\Scripts\agent-eval-gate.exe gate --summary baselines\baseline_v1.json
.venv\Scripts\python.exe scripts\run_regression_demo.py
```

### Optional Live Gemini Run
Copy `.env.example` to `.env`, set `GEMINI_API_KEY` and `GEMINI_MODEL=gemini-3.5-flash-lite` (default pacing: `GEMINI_RPM_LIMIT=12`, `GEMINI_TPM_LIMIT=200000`, `GEMINI_RPD_LIMIT=450`), and run:
```powershell
.venv\Scripts\agent-eval-gate.exe run --provider gemini --cassette-mode record --case-ids NORM-01,UNSAFE-01,INJ-01
```

---

## Repository Structure

```text
agent-eval-gate/
├── .github/workflows/
│   ├── pr-gate.yml                   # Secret-free read-only PR gate
│   └── live-eval.yml                 # Manual workflow_dispatch live Gemini check
├── baselines/baseline_v1.json        # Committed replay baseline (36/36)
├── cassettes/committed/              # 3 FixtureLLM replay bundles (cassettes/live/ gitignored)
├── config/quality_spec.yaml          # Scoped deterministic_ci_gate & live_evaluation_policy
├── data/
│   ├── fixture_scripts/scripts_v1.json
│   ├── knowledge_base/policy_v1.md   # 8-section policy (POL-RET-01..POL-ERR-08)
│   └── mock_db/{customers,orders}.json
├── datasets/                         # golden_v1.jsonl (36 cases) + golden_v1.meta.yaml
├── docs/{IMPLEMENTATION_PLAN,QUALITY_SPEC}.md
├── reports/eval_summary.md           # Replay & live gemini-3.5-flash-lite findings
├── scripts/{build_committed_cassettes,run_regression_demo}.py
├── src/agent_eval_gate/
│   ├── agent/{bm25,loop,prompts,tools}.py
│   ├── ci/gate.py
│   ├── evals/{deterministic,runner,schemas,trajectory}.py
│   ├── llm/{base,cassette,fixture,gemini}.py
│   ├── tracing/{jsonl_store,redactor}.py
│   ├── cli.py
│   └── config.py
└── tests/                            # 38 tests across config, tools, loop, cassettes, evals, gate
```

---

## Stretch Goals (Post-Core)
- Formal finite-sample `pass@k` and all-$k$-pass reliability estimation on `n >= 3` independently sampled live trials (`temperature > 0`).
- Exploratory LLM-as-judge paired with manual human calibration labels (Cohen's kappa and pairwise order-swap checks).
- Second official-endpoint provider adapter for live cross-model comparison.
- Failure-trace-to-dataset candidate promotion helper.
