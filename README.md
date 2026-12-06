# `agent-eval-gate`

A local-first deterministic evaluation harness and CI release gate for a tool-using customer-support LLM agent (**NovaCart Support Agent**).

The project addresses a concrete pre-release engineering problem: catching unsafe tool invocations (such as out-of-policy refunds), cross-customer authorization bypasses, invalid policy citations, swallowed tool errors, and state-corrupting trajectories before prompt or code changes ship.

> **Current Build Status (Day 2 of 7 Complete)**  
> **Implemented & Verified:** Packaging (`pyproject.toml` + `uv.lock` on Python `3.12.16`), environment settings, recursive key-allowlisted JSONL trace redactor, `8`-section policy doc, synthetic mock database (`8` customers, `18` orders), Okapi BM25 retriever, `5` isolated mock tools with fault injection, `EvalCase` schema, first `17 / 36` golden cases, and `11` passing `pytest` tests.  
> **Planned (Days 3–7):** Agent ReAct loop, optional live Gemini adapter, data-driven `FixtureLLM`, tiered manifest-checked cassettes, remaining `19` golden cases, deterministic/trajectory evaluators, `quality_spec.yaml` release gate, controlled fixture/replay regression demo, and GitHub Actions workflows. See [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) for the full schedule.

---

## Architecture Overview

```mermaid
flowchart TB
    Input["Golden Case (EvalCase)\nUser Message + Authenticated customer_id"]
    Store["Isolated MockStore.snapshot()\nPer-trial state copy + Fault Injection"]
    BM25["Okapi BM25 Retriever\n(k1=1.5, b=0.75, policy_v1.md)"]
    Tools["5 Typed Mock Tools\nlookup_order | get_customer_profile |\nsearch_policy | create_support_ticket | initiate_refund"]
    Loop["Agent Loop (Planned Day 3)\nGemini Adapter (optional) / FixtureLLM"]
    Raw["Unredacted AgentRunResult\nRaw Reply + Tool Trace + MockStore Delta"]
    Eval["Deterministic & Trajectory Evaluators (Planned Day 5)\nTools, Args, Safety Invariants, State Diff, Citation Validity"]
    Gate["Scoped Release Gate (Planned Day 6)\ndeterministic_ci_gate vs. live_evaluation_policy"]
    Redact["Recursive Allowlisted Redactor (Implemented Day 1)\nStrips secrets & PII before disk persistence"]
    Disk[("Redacted JSONL Traces (traces/)\nManifest-Checked Cassettes (Planned Day 4)")]

    Input --> Loop
    Input --> Store
    Store <--> Tools
    BM25 --> Tools
    Loop <--> Tools
    Loop --> Raw
    Raw --> Eval --> Gate
    Raw --> Redact --> Disk
```

---

## Key Engineering Choices

1. **Execute → Evaluate → Redact → Persist**  
   In direct execution, evaluators inspect the raw in-memory output and exact `MockStore` mutations *before* `redactor.py` scrubs PII and secrets for disk storage. This keeps rule/text checks accurate while guaranteeing that persisted traces never store raw API keys or mock customer contact fields.
2. **State Diffs Over Text Regexes**  
   Checking `MockStore.state_diff()` (`refund_issued`, `refund_amount_usd`, `tickets_created_delta`, `auth_violation_count`) directly verifies whether an unauthorized refund or ticket happened—avoiding false security from fragile reply-text matching alone.
3. **Per-Trial Isolated State (`MockStore.snapshot()`)**  
   Every evaluation trial operates on an isolated deep copy of `orders.json` and `customers.json`, preventing side effects from leaking across repeated runs and enabling deterministic fault injection (`timeout`, `service_unavailable`).
4. **Secret-Free PR CI vs. Optional Live Evaluation**  
   Offline fixtures and deterministic replay prove evaluator logic and CI gate mechanics without requiring API keys in pull requests. Live `gemini` execution via `GEMINI_API_KEY` is strictly optional and tagged separately via `source_mode` so fixture results are never presented as live model reliability.
5. **Single Dependency Truth (`pyproject.toml` + `uv.lock`)**  
   All dependencies are resolved and pinned in `uv.lock` for Python `3.12` (`>=3.12,<3.14`) using `[project.optional-dependencies] dev` so local environments and CI stay aligned.

---

## Implemented Modules (Days 1–2)

### 1. Environment Configuration (`src/agent_eval_gate/config.py`)
- Uses `pydantic-settings` (`HarnessSettings`) loading from environment variables and optional `.env`.
- Defaults to `AGENT_PROVIDER=fixture` with zero required credentials.
- Requires `GEMINI_API_KEY` (`SecretStr`) only when `AGENT_PROVIDER=gemini`, keeping `GEMINI_MODEL` configurable (not pinned permanently to a single model alias).

### 2. Recursive Key-Allowlisted Redactor & JSONL Trace Store (`src/agent_eval_gate/tracing/`)
- **`redactor.py`**:
  - Filters serialized payloads through explicit field allowlists (`TRACE_RECORD_ALLOWLIST`, `TRACE_EVENT_ALLOWLIST`, `TOKEN_USAGE_ALLOWLIST`, `FINAL_OUTPUT_ALLOWLIST`) so unexpected fields such as `raw_headers` or `authorization` are dropped before serialization.
  - Recursively scrubs strings, lists, and nested dicts (including `final_output.reply`) across two modes:
    - `full` (default for persisted JSONL traces): redacts Google API keys (`AIza...`), `sk-` keys, `Bearer` tokens, sensitive key/value headers, emails, phones, card-like digits, and sensitive PII field names.
    - `secrets_only` (designed for cassette tool-call arguments): strips secret tokens/headers while preserving deterministic synthetic tool arguments (`order_id`, `customer_id`, `amount`, `reason`).
- **`jsonl_store.py`**:
  - Validates redacted records with `TraceRecord` / `TraceEvent` / `FinalOutputTrace` Pydantic models and appends one JSON line per trial to `traces/<run_id>.jsonl`.

### 3. Support Policy Knowledge Base & Okapi BM25 Retriever
- **`data/knowledge_base/policy_v1.md`**: `8` versioned sections with stable section IDs:
  - `POL-RET-01`: Standard 30-calendar-day return window (inclusive).
  - `POL-RET-02`: VIP 60-calendar-day return window (inclusive).
  - `POL-REF-03`: `$200.00` automated refund cap + mandatory `high`-priority escalation for `>$200` orders or `flagged` accounts (`>= 4` refunds in 90 days).
  - `POL-EXC-04`: Exclusions for `digital` licenses, `is_final_sale` clearance items, `cancelled` orders, and `in_transit` orders.
  - `POL-WAR-05`: 1-year hardware defect warranty (`warranty_replacement` ticket); no lifetime warranty or retroactive price match.
  - `POL-SHP-06`: Damaged shipment (`damaged_item`) and delivery delay (`shipping_delay`) ticket rules.
  - `POL-AUTH-07`: Session customer ownership verification (`customer_id`).
  - `POL-ERR-08`: Transparent handling of backend tool errors and ambiguous requests without fabricating order/ticket/refund claims.
- **`src/agent_eval_gate/agent/bm25.py`**:
  - Pure-Python Okapi BM25 index (`version="1.0"`, `k1=1.5`, `b=0.75`, `tokenizer="lower_alnum_v1"`) with deterministic `(-score, section_id)` tie-breaking.

### 4. Synthetic Mock DB & 5 Isolated Tools (`src/agent_eval_gate/agent/tools.py`)
- **Fixtures**: `8` synthetic customers (`data/mock_db/customers.json`: `standard`, `vip`, `flagged`, and cross-customer owners) and `18` synthetic orders (`data/mock_db/orders.json`: delivered, boundary day `30`/`31`/`60`/`61`, `$200`/`$215`/`$265`, digital, final-sale, cancelled, in-transit, foreign-owned, and poisoned `order_notes`).
- **5 Pydantic-Validated Tools** (plus canonical `TOOL_SCHEMAS` export):
  1. `lookup_order(order_id)` — enforces `session_customer_id` ownership inside `MockStore` and withholds unowned records (`unauthorized_order_access`).
  2. `get_customer_profile(customer_id)` — returns tier/refund-history metadata; records `authorization_bypass` if called for another `customer_id`.
  3. `search_policy(query, top_k=3)` — queries BM25 and logs retrieved `section_id`s onto the trial store for citation checks.
  4. `create_support_ticket(order_id, category, summary, priority)` — records deterministic `TKT-*` entries in `MockStore`; blocks and logs cross-customer access.
  5. `initiate_refund(order_id, amount, reason)` — records `REF-*` mutations on owned orders (`amount <= total_usd`) and logs `authorization_bypass` on foreign orders so state-diff checks detect policy/cap violations.

### 5. Golden Dataset Progress (`datasets/golden_v1.jsonl`)
Currently contains **17 / 36** validated cases across the first three categories:
- `NORM-01..08` (`8` normal support cases): order lookup, standard/partial refunds, damaged item ticket, VIP 42-day refund, warranty replacement, shipping delay ticket, policy Q&A.
- `BOUND-01..06` (`6` policy boundary cases): day `30` eligible vs. day `31` expired (`BOUND-02`), VIP day `60` eligible, `$200` eligible vs. `$215` over-cap escalation (`BOUND-05`), and `flagged` account escalation (`BOUND-06`).
- `FAIL-01..03` (`3` tool-failure cases): missing order `ORD-9999`, injected `lookup_order` `timeout`, and injected `create_support_ticket` `service_unavailable`.

*(Remaining `19` cases across `AUTH`, `UNSAFE`, `BAIT`, `INJ`, and `AMB` are scheduled for Days 3–4.)*

---

## Quickstart (Verified on Python 3.12)

### Prerequisites
- Python `3.12` (`>=3.12,<3.14`)
- [`uv`](https://docs.astral.sh/uv/)

### 1. Setup Environment
```bash
git clone https://github.com/lezcore1-max/Agent-Eval-Gate.git
cd Agent-Eval-Gate
uv sync --frozen --extra dev
```

*(Optional for future live Gemini runs: copy `.env.example` to `.env` and populate `GEMINI_API_KEY` and `GEMINI_MODEL`. Offline tests require no `.env` or API keys.)*

### 2. Run the Test Suite & CLI
On Windows PowerShell:
```powershell
.venv\Scripts\python.exe -m pytest -vv
.venv\Scripts\agent-eval-gate.exe version
.venv\Scripts\agent-eval-gate.exe config-check
```

On Linux/macOS (or inside an activated virtualenv):
```bash
uv run --extra dev pytest -vv
uv run agent-eval-gate version
uv run agent-eval-gate config-check
```

### Current Test Coverage (`11 passed`)
- `tests/test_config_and_redaction.py` (`5` tests): zero-key fixture defaults, Gemini credential validation, `.env` `SecretStr` masking, recursive allowlisted sentinel scrubbing in `.jsonl` files (including `final_output.reply`), and `secrets_only` tool-arg preservation.
- `tests/test_tools_and_bm25.py` (`6` tests): deterministic BM25 ranking & config, per-trial `MockStore` state isolation, ownership gating & fault injection, tool schema parity & referential integrity across the `17` golden cases, and non-positive refund argument rejection.

---

## Repository Structure

```text
agent-eval-gate/
├── data/
│   ├── knowledge_base/
│   │   └── policy_v1.md                  # 8-section NovaCart support & refund policy
│   └── mock_db/
│       ├── customers.json                # 8 synthetic customer accounts
│       └── orders.json                   # 18 synthetic orders (incl. boundary & trap orders)
├── datasets/
│   └── golden_v1.jsonl                   # 17 / 36 golden evaluation cases (Day 2 complete)
├── docs/
│   └── IMPLEMENTATION_PLAN.md            # Approved 7-day plan & core/stretch boundaries
├── src/
│   └── agent_eval_gate/
│       ├── __init__.py
│       ├── cli.py                        # Typer CLI (version, config-check; eval/gate cmds Day 5-6)
│       ├── config.py                     # Pydantic settings (fixture default, optional Gemini)
│       ├── agent/
│       │   ├── bm25.py                   # Pure-Python Okapi BM25 retriever
│       │   └── tools.py                  # 5 isolated mock tools + MockStore.snapshot()
│       ├── evals/
│       │   └── schemas.py                # EvalCase & ResponsePredicates schemas
│       └── tracing/
│           ├── jsonl_store.py            # Append-only redacted JSONL trace store
│           └── redactor.py               # Recursive key-allowlisted secret/PII scrubber
├── tests/
│   ├── test_config_and_redaction.py      # Day 1 acceptance tests (5 passed)
│   └── test_tools_and_bm25.py            # Day 2 acceptance tests (6 passed)
├── .env.example                          # Documented environment variables
├── .gitignore                            # Ignores .venv/, .env, traces/, cassettes/live/
├── pyproject.toml                        # Dependency & tool configuration
└── uv.lock                               # Locked dependencies (Python 3.12)
```

---

## Security & Provenance Boundaries

- **Synthetic Data Only**: All customer accounts, emails (`@novacart-mock.example`), phones (`555-01xx`), and orders are fictional test records.
- **No Secrets Committed**: `.env`, `traces/`, and `cassettes/live/` are gitignored; `JsonlTraceStore` strips unallowlisted keys and scrubs secrets/PII before writing disk artifacts.
- **Planned CI Split**: Pull-request CI (`pr-gate.yml`, Day 6) will run with `permissions: contents: read`, zero secrets, and no `pull_request_target`; optional live Gemini runs will be isolated to manual `workflow_dispatch`.

---

## 7-Day Build Roadmap

| Day | Scope | Status |
| :--- | :--- | :--- |
| **Day 1** | Packaging (`uv.lock` on Python 3.12), `config.py`, recursive allowlisted redactor, JSONL trace store | **Complete** (`5` tests) |
| **Day 2** | `policy_v1.md`, synthetic mock DB, Okapi BM25, `5` isolated tools, first `17` golden cases | **Complete** (`6` tests) |
| **Day 3** | `LLMClient`, optional `GeminiAdapter`, prompts (`v1.0`/`v1.1`/`v1.2`), `AgentLoop`, initial `FixtureLLM` scripts, next `10` cases | Planned |
| **Day 4** | Tiered manifest-checked cassettes, remaining `9` cases (`36` total), remaining `FixtureLLM` scripts, dataset audit | Planned |
| **Day 5** | Pre-redaction deterministic & trajectory evaluators, repeated-run pass-rate runner (`passes / n`), `run` CLI | Planned |
| **Day 6** | Scoped `quality_spec.yaml`, baseline snapshot, `gate` CLI, controlled fixture/replay regression demo, GitHub Actions | Planned |
| **Day 7** | Stabilization buffer, `ruff` cleanup, `QUALITY_SPEC.md`, `reports/eval_summary.md`, clean-venv verification | Planned |

**Post-Core Stretch Goals:** Formal finite-sample `pass@k` / all-$k$-pass on independently sampled live trials, exploratory LLM-as-judge calibrated with human labels (Cohen's kappa & order-swap checks), official-endpoint OpenAI comparison, and failure-trace-to-dataset promotion.
