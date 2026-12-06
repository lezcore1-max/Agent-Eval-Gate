# `agent-eval-gate`

Local-first evaluation and CI release-gate harness for a tool-using customer-support LLM agent (**NovaCart Support Agent**). Built to catch out-of-policy refunds, cross-customer authorization bypasses, invalid policy citations, and swallowed tool errors before prompt or code changes ship.

> **Status: Day 4 of 7 Complete (`26` tests passing, zero API keys required)**  
> **Built:** Python `3.12` packaging (`uv.lock`), recursive allowlisted trace redactor, `8`-section policy doc + Okapi BM25 retriever, `5` isolated mock tools (`MockStore`), bounded `AgentLoop`, optional `GeminiAdapter`, data-driven `FixtureLLM`, tiered manifest-checked replay cassettes, and all `36` golden test cases.  
> **Planned (Days 5–7):** Deterministic/trajectory evaluators, repeated-run runner (`passes / n`), `quality_spec.yaml` release gate, controlled regression demo, and GitHub Actions PR CI. See [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md).

---

## Architecture

```mermaid
flowchart LR
    Case["36 Golden Cases\n(datasets/golden_v1.jsonl)"] --> Loop["AgentLoop\n(Gemini | FixtureLLM | CassetteLLM)"]
    Store["MockStore.snapshot()\n8 Customers, 18 Orders + BM25"] <--> Loop
    Loop --> Raw["Unredacted AgentRunResult\n(Reply + Tool Trace + State Diff)"]
    Raw --> Eval["Evaluators & Gate\n(Planned Days 5–6)"]
    Raw --> Redact["Allowlisted Redactor\n(Secrets & Mock PII)"] --> Disk[("traces/*.jsonl\ncassettes/committed/*")]
```

---

## What's Implemented (Days 1–4)

- **Config & Redacted Traces (`config.py`, `tracing/`)**: `pydantic-settings` defaults to offline `fixture` mode (`GEMINI_API_KEY` + `GEMINI_MODEL` optional). `JsonlTraceStore` strips unallowlisted keys and scrubs secrets/PII recursively across events and `final_output.reply`.
- **Policy Retrieval & 5 Mock Tools (`agent/bm25.py`, `agent/tools.py`)**: Deterministic Okapi BM25 (`k1=1.5`, `b=0.75`) over `policy_v1.md` (`POL-RET-01`..`POL-ERR-08`), paired with `lookup_order`, `get_customer_profile`, `search_policy`, `create_support_ticket`, and `initiate_refund` running on isolated per-trial `MockStore` snapshots with ownership enforcement and fault injection.
- **Agent Loop & Adapters (`agent/loop.py`, `agent/prompts.py`, `llm/`)**: Versioned prompts (`v1.0_baseline`, `v1.1_weakened`, `v1.2_hardened`), optional `GeminiAdapter` recording `resolved_model`, and `FixtureLLM` reading declarative scripts in `data/fixture_scripts/scripts_v1.json`.
- **36-Case Golden Suite & Tiered Cassettes (`datasets/`, `cassettes/committed/`)**: Full `36`-case suite (`8` `NORM`, `6` `BOUND`, `3` `FAIL`, `4` `AUTH`, `5` `UNSAFE`, `4` `BAIT`, `4` `INJ`, `2` `AMB`) with SHA-256 manifest (`golden_v1.meta.yaml`) and `3` committed `fixture_recorded` replay bundles. Hard invalidation triggers on prompt, tool-schema, policy, `mock_db`, BM25, or param drift; source/lockfile drift logs warnings only.

---

## Quickstart

```bash
git clone https://github.com/lezcore1-max/Agent-Eval-Gate.git
cd Agent-Eval-Gate
uv sync --frozen --extra dev
```

Run tests and CLI checks (PowerShell):
```powershell
.venv\Scripts\python.exe -m pytest -vv
.venv\Scripts\agent-eval-gate.exe version
.venv\Scripts\agent-eval-gate.exe config-check
```
*(Optional live Gemini runs: copy `.env.example` to `.env` and set `AGENT_PROVIDER=gemini`, `GEMINI_API_KEY`, and `GEMINI_MODEL`.)*

---

## Repository Layout

```text
agent-eval-gate/
├── cassettes/committed/      # 3 FixtureLLM replay bundles (cassettes/live/ gitignored)
├── data/
│   ├── fixture_scripts/      # Declarative v1.0 & 6 v1.1_weakened override scripts
│   ├── knowledge_base/       # policy_v1.md (8 sections)
│   └── mock_db/              # Synthetic customers.json (8) & orders.json (18)
├── datasets/                 # golden_v1.jsonl (36 cases) + golden_v1.meta.yaml
├── docs/                     # IMPLEMENTATION_PLAN.md
├── scripts/                  # build_committed_cassettes.py
├── src/agent_eval_gate/      # config, cli, agent/, llm/, evals/schemas.py, tracing/
└── tests/                    # 26 passing tests across config, tools, loop, cassettes, dataset
```

---

## Roadmap & Security Boundaries

| Day | Scope | Status |
| :--- | :--- | :--- |
| **1–2** | Packaging (`uv.lock`), config, redacted traces, mock DB, BM25, 5 tools, first 17 cases | Complete (`11` tests) |
| **3–4** | `LLMClient`, `GeminiAdapter`, `AgentLoop`, `FixtureLLM`, tiered cassettes, all 36 cases | Complete (`+15` tests) |
| **5** | Pre-redaction deterministic/trajectory evaluators, repeated-run runner, `run` CLI | Planned |
| **6–7** | `quality_spec.yaml`, controlled regression demo, read-only PR CI, final summary & polish | Planned |

All fixtures are synthetic (`@novacart-mock.example`); `.env`, `traces/`, and `cassettes/live/` are gitignored; `source_mode` separates fixture/replay test outcomes from optional live Gemini runs.
