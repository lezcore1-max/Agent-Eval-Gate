"""Tiered manifest-validated cassette recorder and replayer."""

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agent_eval_gate.agent.bm25 import BM25_CONFIG
from agent_eval_gate.agent.prompts import get_prompt_sha256
from agent_eval_gate.agent.tools import TOOL_SCHEMAS
from agent_eval_gate.llm.base import (
    ChatMessage,
    LLMClient,
    LLMRequestParams,
    LLMResponse,
    TokenUsage,
    ToolCallRequest,
    canonical_json,
    compute_canonical_redacted_request_sha256,
    compute_request_params_hash,
    sha256_text,
)
from agent_eval_gate.tracing.redactor import redact_value

CassetteSourceMode = Literal["fixture_recorded", "live_recorded"]
CassetteOperationMode = Literal["read_only", "record"]


class StaleCassetteError(RuntimeError):
    """Raised when hard invalidation keys in a cassette manifest drift from current repo state."""


class CassetteMissError(KeyError):
    """Raised when a replay lookup misses in read_only cassette mode."""


class HardInvalidationKeys(BaseModel):
    """Domain and request contract hashes that invalidate stale cassettes on mismatch."""

    prompt_version: str
    prompt_sha256: str
    tool_schema_sha256: str
    policy_sha256: str
    mock_db_sha256: str
    bm25_config: dict[str, Any]
    request_params_hash: str


class InformationalMetadata(BaseModel):
    """Provenance hashes that emit drift warnings without breaking secret-free PR CI."""

    agent_source_sha256: str
    lockfile_sha256: str
    sdk_version: str


class CassetteEntry(BaseModel):
    """Single scrubbed request-response turn saved in a cassette bundle."""

    response: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)


class CassetteManifest(BaseModel):
    """Top-level manifest for one prompt-version cassette bundle."""

    manifest_version: str = "1.0"
    source_mode: CassetteSourceMode
    provider: str
    requested_model: str
    resolved_model: str
    recorded_at_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat().replace("+00:00", "Z")
    )
    redacted: bool = True
    canonicalization: str = "redacted_json_sorted_keys_v1"
    hard_invalidation_keys: HardInvalidationKeys
    informational_metadata: InformationalMetadata
    entries: dict[str, CassetteEntry] = Field(default_factory=dict)


def _normalized_text_sha256(path: Path) -> str:
    """Hash UTF-8 text with normalized LF line endings for Windows/Linux parity."""
    normalized = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    return sha256_text(normalized)


def compute_mock_db_sha256(
    orders_path: Path = Path("data/mock_db/orders.json"),
    customers_path: Path = Path("data/mock_db/customers.json"),
) -> str:
    """Compute canonical JSON hash over synthetic orders and customers fixtures."""
    orders = json.loads(orders_path.read_text(encoding="utf-8"))
    customers = json.loads(customers_path.read_text(encoding="utf-8"))
    return sha256_text(canonical_json({"orders": orders, "customers": customers}))


def compute_agent_source_sha256(agent_dir: Path = Path("src/agent_eval_gate/agent")) -> str:
    """Compute LF-normalized SHA-256 over all Python files in the agent package."""
    parts: list[str] = []
    for py_file in sorted(agent_dir.glob("*.py")):
        rel = py_file.name
        content = py_file.read_text(encoding="utf-8").replace("\r\n", "\n")
        parts.append(f"### {rel}\n{content}")
    return sha256_text("\n".join(parts))


def compute_lockfile_sha256(lockfile_path: Path = Path("uv.lock")) -> str:
    """Compute LF-normalized SHA-256 of uv.lock when present."""
    if not lockfile_path.exists():
        return "missing"
    return _normalized_text_sha256(lockfile_path)


def compute_current_hard_keys(
    prompt_version: str,
    params: LLMRequestParams,
    policy_path: Path = Path("data/knowledge_base/policy_v1.md"),
    orders_path: Path = Path("data/mock_db/orders.json"),
    customers_path: Path = Path("data/mock_db/customers.json"),
) -> HardInvalidationKeys:
    """Build current hard invalidation hashes from active prompt, schemas, policy, DB, and BM25."""
    return HardInvalidationKeys(
        prompt_version=prompt_version,
        prompt_sha256=get_prompt_sha256(prompt_version),
        tool_schema_sha256=sha256_text(canonical_json(TOOL_SCHEMAS)),
        policy_sha256=_normalized_text_sha256(policy_path),
        mock_db_sha256=compute_mock_db_sha256(
            orders_path=orders_path, customers_path=customers_path
        ),
        bm25_config=dict(BM25_CONFIG),
        request_params_hash=compute_request_params_hash(params),
    )


def compute_current_info_metadata(
    sdk_version: str = "unknown",
    agent_dir: Path = Path("src/agent_eval_gate/agent"),
    lockfile_path: Path = Path("uv.lock"),
) -> InformationalMetadata:
    """Build current informational provenance hashes (warning-only on drift)."""
    return InformationalMetadata(
        agent_source_sha256=compute_agent_source_sha256(agent_dir=agent_dir),
        lockfile_sha256=compute_lockfile_sha256(lockfile_path=lockfile_path),
        sdk_version=sdk_version,
    )


class CassetteLLM:
    """LLMClient wrapper providing tiered manifest-validated recording and replay."""

    def __init__(
        self,
        bundle_dir: Path | str,
        mode: CassetteOperationMode = "read_only",
        prompt_version: str = "v1.0_baseline",
        params: LLMRequestParams | None = None,
        delegate: LLMClient | None = None,
        policy_path: Path | str = Path("data/knowledge_base/policy_v1.md"),
        orders_path: Path | str = Path("data/mock_db/orders.json"),
        customers_path: Path | str = Path("data/mock_db/customers.json"),
        agent_dir: Path | str = Path("src/agent_eval_gate/agent"),
        lockfile_path: Path | str = Path("uv.lock"),
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.manifest_path = self.bundle_dir / "manifest.json"
        self.mode = mode
        self.prompt_version = prompt_version
        self.params = params or LLMRequestParams()
        self.delegate = delegate
        self.policy_path = Path(policy_path)
        self.orders_path = Path(orders_path)
        self.customers_path = Path(customers_path)
        self.agent_dir = Path(agent_dir)
        self.lockfile_path = Path(lockfile_path)
        self.drift_warnings: list[str] = []
        self._manifest: CassetteManifest | None = None

        if self.mode == "record" and self.delegate is None:
            raise ValueError("CassetteLLM in 'record' mode requires a delegate LLMClient.")

        if self.mode == "read_only":
            self._manifest = self._load_and_validate_manifest()
            self.provider_name = self._manifest.provider
            self.requested_model = self._manifest.requested_model
        else:
            assert self.delegate is not None
            self.provider_name = self.delegate.provider_name
            self.requested_model = self.delegate.requested_model

    @property
    def manifest(self) -> CassetteManifest | None:
        """Return currently loaded or recorded CassetteManifest."""
        return self._manifest

    def _current_hard_keys(self, params: LLMRequestParams) -> HardInvalidationKeys:
        return compute_current_hard_keys(
            prompt_version=self.prompt_version,
            params=params,
            policy_path=self.policy_path,
            orders_path=self.orders_path,
            customers_path=self.customers_path,
        )

    def _load_and_validate_manifest(self) -> CassetteManifest:
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Cassette manifest not found: {self.manifest_path}")
        manifest = CassetteManifest.model_validate_json(
            self.manifest_path.read_text(encoding="utf-8")
        )

        expected_hard = self._current_hard_keys(self.params)
        recorded_hard = manifest.hard_invalidation_keys
        hard_mismatches: list[str] = []
        for field_name in HardInvalidationKeys.model_fields:
            rec_val = getattr(recorded_hard, field_name)
            cur_val = getattr(expected_hard, field_name)
            if rec_val != cur_val:
                hard_mismatches.append(f"{field_name} (recorded={rec_val!r}, current={cur_val!r})")

        if hard_mismatches:
            joined = "; ".join(hard_mismatches)
            raise StaleCassetteError(
                f"Cassette {self.manifest_path} failed hard invalidation check: {joined}"
            )

        current_info = compute_current_info_metadata(
            sdk_version=manifest.informational_metadata.sdk_version,
            agent_dir=self.agent_dir,
            lockfile_path=self.lockfile_path,
        )
        for field_name in ("agent_source_sha256", "lockfile_sha256"):
            rec_val = getattr(manifest.informational_metadata, field_name)
            cur_val = getattr(current_info, field_name)
            if rec_val != cur_val:
                warning = (
                    f"Informational drift on {field_name} in {self.manifest_path}: "
                    f"recorded={rec_val[:12]} current={cur_val[:12]}"
                )
                if warning not in self.drift_warnings:
                    self.drift_warnings.append(warning)

        return manifest

    def _save_manifest(self, manifest: CassetteManifest) -> None:
        self.bundle_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            manifest.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )

    def generate(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[dict[str, Any]],
        params: LLMRequestParams,
        case_id: str | None = None,
        prompt_version: str | None = None,
    ) -> LLMResponse:
        """Replay a verified cassette entry or record a redacted delegate turn."""
        active_prompt = prompt_version or self.prompt_version
        if active_prompt != self.prompt_version:
            raise ValueError(
                f"CassetteLLM configured for prompt_version={self.prompt_version!r}, "
                f"received {active_prompt!r}."
            )

        if self.mode == "read_only":
            assert self._manifest is not None
            current_params_hash = compute_request_params_hash(params)
            if current_params_hash != self._manifest.hard_invalidation_keys.request_params_hash:
                raise StaleCassetteError(
                    f"request_params_hash mismatch for {self.manifest_path}: "
                    f"recorded={self._manifest.hard_invalidation_keys.request_params_hash} "
                    f"current={current_params_hash}"
                )

            req_key = compute_canonical_redacted_request_sha256(
                provider=self._manifest.provider,
                requested_model=self._manifest.requested_model,
                params=params,
                messages=messages,
                tools=tools,
            )
            entry = self._manifest.entries.get(req_key)
            if entry is None:
                raise CassetteMissError(
                    f"No cassette entry for canonical request hash {req_key} "
                    f"in {self.manifest_path}"
                )

            return LLMResponse(
                requested_model=self._manifest.requested_model,
                resolved_model=self._manifest.resolved_model,
                sdk_version=self._manifest.informational_metadata.sdk_version,
                source_mode="replay",
                final_text=entry.response,
                tool_calls=list(entry.tool_calls),
                usage=entry.usage,
            )

        # Record mode
        assert self.delegate is not None
        response = self.delegate.generate(
            messages=messages,
            tools=tools,
            params=params,
            case_id=case_id,
            prompt_version=active_prompt,
        )

        source_mode: CassetteSourceMode = (
            "fixture_recorded" if self.delegate.provider_name == "fixture" else "live_recorded"
        )
        hard_keys = self._current_hard_keys(params)
        info_meta = compute_current_info_metadata(
            sdk_version=response.sdk_version,
            agent_dir=self.agent_dir,
            lockfile_path=self.lockfile_path,
        )

        if self._manifest is None:
            self._manifest = CassetteManifest(
                source_mode=source_mode,
                provider=self.delegate.provider_name,
                requested_model=response.requested_model,
                resolved_model=response.resolved_model,
                hard_invalidation_keys=hard_keys,
                informational_metadata=info_meta,
            )

        req_key = compute_canonical_redacted_request_sha256(
            provider=self.delegate.provider_name,
            requested_model=self.delegate.requested_model,
            params=params,
            messages=messages,
            tools=tools,
        )

        scrubbed_text, _ = redact_value(response.final_text, mode="full")
        scrubbed_calls: list[ToolCallRequest] = []
        for tc in response.tool_calls:
            scrubbed_args, _ = redact_value(tc.arguments, mode="secrets_only")
            scrubbed_calls.append(
                ToolCallRequest(
                    call_id=tc.call_id,
                    name=tc.name,
                    arguments=scrubbed_args,
                )
            )

        self._manifest.entries[req_key] = CassetteEntry(
            response=scrubbed_text,
            tool_calls=scrubbed_calls,
            usage=response.usage,
        )
        self._save_manifest(self._manifest)
        return response
