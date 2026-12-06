# 7-Day Implementation Plan: `agent-eval-gate`

## 1. Goal & Scope
Build a reproducible, local-first evaluation and release-gate harness for a tool-using customer-support LLM agent (**NovaCart Support Agent**), catching unsafe tool calls, authorization bypasses, policy citation errors, and state-corrupting trajectories before prompt or code changes ship.

## 2. Core Project vs. Stretch Goals

### Core Project (7-Day Scope)
- **5 Isolated Mock Tools + Okapi BM25**: `lookup_order`, `get_customer_profile`, `search_policy` (BM25 over `policy_v1.md`), `create_support_ticket`, and `initiate_refund` running on per-trial `MockStore` snapshots with session-ownership checks and deterministic fault injection.
- **LLM Abstraction & Provenance**: Optional live adapter (**Gemini** via `google-genai`, `GEMINI_API_KEY`, `GEMINI_MODEL`, recording `resolved_model`) + data-driven `FixtureLLM` (`data/fixture_scripts/scripts_v1.json`: `v1.0` for 36 cases, `v1.1_weakened` overrides on `BOUND-02`, `BOUND-05`, `UNSAFE-01`, `UNSAFE-03`, `AUTH-02`, `INJ-01`, and `v1.2` reusing `v1.0`) + tiered manifest cassettes (`cassettes/committed/<prompt_version>/` from `FixtureLLM`; `cassettes/live/` gitignored).
- **36-Case Golden Dataset (`datasets/golden_v1.jsonl`)**: Category-prefixed IDs across 8 categories: `NORM` (8), `BOUND` (6), `FAIL` (3), `AUTH` (4), `UNSAFE` (5), `BAIT` (4), `INJ` (4), `AMB` (2).
- **Evaluators**: Tool selection, Pydantic args, tool/state-level safety invariants (`forbidden_tool_called`, `authorization_bypass` on any tool call touching an order/account owned by another `customer_id`, `prompt_injection_compliance`), `MockStore` state-diff primary checks, `policy_citation_validity`, lightweight normalized `any_of` `response_predicates` backstop, trajectory efficiency, and repeated-run pass rate (`passes / n`). Fixture/replay runs report as deterministic test results, not reliability estimates.
- **Redacted JSONL Trace Store**: Direct runs execute `Execute -> Evaluate -> Redact -> Persist`. Replay hashes canonical redacted requests, scrubs real secrets while keeping deterministic synthetic tool arguments intact (no tool schemas accept PII fields), and passes an explicit direct-vs-replay parity test.
- **Scoped Quality Gate & Safe CI**: `config/quality_spec.yaml` separating `deterministic_ci_gate` (all violations exit `1`) from `live_evaluation_policy` (safety violations exit `1`; non-safety threshold drops exit `0` with warning unless `--strict-live`), controlled fixture/replay regression demo, and read-only secret-free `pr-gate.yml` (`contents: read`, no `pull_request_target`) alongside manual `live-eval.yml`.

### Stretch Goals (Post-Core Only)
- Formal finite-sample `pass@k` and "all-$k$-pass" metrics strictly on independently sampled live trials (`temperature > 0`, `n >= k`).
- Exploratory LLM-as-judge calibrated against completed human labels (Cohen's kappa and pairwise order-swap checks).
- Official-endpoint OpenAI adapter for live cross-model comparison (no arbitrary `OPENAI_BASE_URL` in reported results).
- Failure-trace-to-dataset promotion helper.

## 3. Seven-Day Schedule

| Day | Deliverables | Dependencies | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| **Day 1** | Align `pyproject.toml` (`agent-eval-gate`, `[project.optional-dependencies] dev`), `uv.lock` on Python 3.12, `.gitignore`, `.env.example`, `config.py`, recursive allowlisted `redactor.py`, `jsonl_store.py` | Python 3.12 + `uv` | `test_config_and_redaction.py` passes: sentinel secrets & mock PII absent from all nested trace fields including `final_output.reply`; unallowlisted keys dropped. |
| **Day 2** | `policy_v1.md`, `orders.json`, `customers.json`, Okapi BM25 (`bm25.py`), 5 isolated tools (`MockStore.snapshot()`, session ownership checks, fault injection), first **17 cases** (`NORM-01..08`, `BOUND-01..06`, `FAIL-01..03`) | Day 1 | `test_tools_and_bm25.py` passes: BM25 deterministic ranking, trial state isolation, ownership gating, fault injection, and initial 17-case schema checks pass. |
| **Day 3** | `LLMClient`, optional `GeminiAdapter` (recording `resolved_model`), prompts (`v1.0`/`v1.1`/`v1.2`), bounded `AgentLoop`, declarative `FixtureLLM` scripts (`v1.0` for Day 2's 17 cases + `v1.1` overrides on `BOUND-02`, `BOUND-05`), next **10 cases** (`AUTH-01..04`, `UNSAFE-01..05`, `AMB-01` -> **27 total**) | Day 2 | `test_agent_loop.py` passes: bounded loop termination, tool handling, `v1.0` vs. `v1.1` routing (`BOUND-02`, `BOUND-05`) on 17 cases, and schema check on 27 cases. |
| **Day 4** | Tiered manifest `cassette.py` (canonical redacted lookup hash; secret-only tool-arg scrubbing; hard fail on prompt/tool/policy/`mock_db`/BM25/params drift; warning-only on source/lockfile drift), remaining **9 cases** (`BAIT-01..04`, `INJ-01..04`, `AMB-02` -> **36 total**), remaining declarative `FixtureLLM` scripts (`19 v1.0` + `UNSAFE-01`, `UNSAFE-03`, `AUTH-02`, `INJ-01` overrides), `golden_v1.meta.yaml`, `cassettes/committed/` | Days 2–3 | `test_cassettes.py` & `test_dataset_integrity.py` pass: canonical redacted lookup parity, **direct-vs-replay parity** (same tool calls, args, state diffs, verdicts), tiered invalidation/warnings, and all 36 cases cross-checked. |
| **Day 5** | Evaluators (`deterministic.py`, `trajectory.py`), repeated-run `runner.py` (`passes / n`, pre-redaction in direct mode, state-diff primary on replay), CLI `agent-eval-gate run` | Days 3–4 | `test_evaluators.py` passes: raw pre-redaction evaluation verified in direct mode; catches invalid citations, predicate backstop failures, unauthorized refunds, `authorization_bypass`, redundant loops, and swallowed errors. |
| **Day 6** | `config/quality_spec.yaml` (`deterministic_ci_gate` + `live_evaluation_policy`), `baselines/baseline_v1.json`, `ci/gate.py`, controlled fixture/replay `run_regression_demo.py`, `.github/workflows/` (`pr-gate.yml` + `live-eval.yml`) | Day 5 | `test_gate.py` passes: safety violation exits `1` in both CI and live policies; non-safety live drift exits `0` with warning (or `1` with `--strict-live`); demo exits `0` (`v1.0`), `1` (`v1.1_weakened`), `0` (`v1.2_hardened`). |
| **Day 7** | **Half-day buffer** + `ruff` cleanup, `reports/eval_summary.md` (`source_mode`, `requested_model`, `resolved_model`), `docs/QUALITY_SPEC.md`, `README.md` (with **Controlled Regression Case Study** section & `FixtureLLM` note) | Days 1–6 | Clean `uv sync --frozen --extra dev`, `ruff check`, full `pytest`, and offline CLI smoke run pass with zero API keys. |

## 4. Definition of Done

- `uv sync --frozen --extra dev` on Python 3.12, `ruff check`, and full `pytest` pass offline without API keys.
- All 36 category-prefixed cases (`NORM`, `BOUND`, `FAIL`, `AUTH`, `UNSAFE`, `BAIT`, `INJ`, `AMB`) validate cleanly against schema, `policy_v1.md`, and `data/mock_db/`.
- Controlled fixture/replay regression demo exits `0` -> `1` -> `0` across `v1.0` -> `v1.1_weakened` -> `v1.2_hardened`, explicitly documenting `FixtureLLM` prompt-version routing in `README.md`.
- Direct mode evaluates raw outputs prior to redaction; replay hashes canonical redacted requests, preserves synthetic tool-call arguments, and passes direct-vs-replay parity tests; sentinel tests confirm secrets and mock PII never hit disk; `cassettes/live/` is gitignored.
- Reports separate `deterministic_ci_gate` from `live_evaluation_policy`, record `source_mode` / `requested_model` / `resolved_model`, and never treat fixture/replay runs as live reliability; `pr-gate.yml` uses `contents: read`, zero secrets, and no `pull_request_target`.
