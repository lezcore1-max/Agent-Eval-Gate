"""Append-only local JSONL trace store with mandatory pre-write redaction."""

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agent_eval_gate.tracing.redactor import redact_trace_payload

SourceMode = Literal["fixture", "replay", "live"]


class TraceEvent(BaseModel):
    """Single execution span inside an agent trial trace."""

    span_type: Literal["llm_call", "retrieval", "tool_call"]
    name: str
    duration_ms: float = Field(default=0.0, ge=0.0)
    status: Literal["ok", "error"] = "ok"
    input_redacted: dict[str, Any] = Field(default_factory=dict)
    output_redacted: dict[str, Any] = Field(default_factory=dict)
    token_usage: dict[str, int] | None = None


class FinalOutputTrace(BaseModel):
    """Structured final output captured for trace logging."""

    resolution: str
    cited_policy_ids: list[str] = Field(default_factory=list)
    reply: str
    parse_error: str | None = None


class TraceRecord(BaseModel):
    """Top-level redacted record for one evaluation trial."""

    trace_id: str
    run_id: str
    case_id: str
    trial_idx: int = Field(default=0, ge=0)
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat().replace("+00:00", "Z")
    )
    provider: str
    requested_model: str
    resolved_model: str
    source_mode: SourceMode
    prompt_version: str
    events: list[TraceEvent] = Field(default_factory=list)
    final_output: FinalOutputTrace
    redaction_applied: bool = True
    redacted_field_count: int = Field(default=0, ge=0)


class JsonlTraceStore:
    """Writes and reads allowlisted, recursively redacted JSONL traces."""

    def __init__(self, trace_dir: Path | str = Path("traces")) -> None:
        self.trace_dir = Path(trace_dir)

    def trace_file(self, run_id: str) -> Path:
        """Return the JSONL file path for a given run identifier."""
        safe_run_id = run_id.replace("/", "_").replace("\\", "_")
        return self.trace_dir / f"{safe_run_id}.jsonl"

    def write_trace(self, record: TraceRecord | Mapping[str, Any]) -> TraceRecord:
        """Allowlist, redact recursively, validate, and append one trace record."""
        raw_dict = record.model_dump() if isinstance(record, TraceRecord) else dict(record)
        scrubbed_dict = redact_trace_payload(raw_dict)
        validated = TraceRecord.model_validate(scrubbed_dict)

        path = self.trace_file(validated.run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(validated.model_dump_json() + "\n")
        return validated

    def read_traces(self, run_id: str) -> list[TraceRecord]:
        """Read and validate all persisted trace records for a run."""
        path = self.trace_file(run_id)
        if not path.exists():
            return []
        records: list[TraceRecord] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    records.append(TraceRecord.model_validate_json(stripped))
        return records
