"""Environment-driven configuration for agent-eval-gate."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

AgentProvider = Literal["fixture", "gemini"]
CassetteMode = Literal["off", "read_only", "record"]


class HarnessSettings(BaseSettings):
    """Typed runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    agent_provider: AgentProvider = "fixture"
    agent_prompt_version: str = "v1.0_baseline"
    agent_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    agent_max_steps: int = Field(default=8, ge=1, le=20)

    gemini_api_key: SecretStr | None = None
    # Model alias/ID is configurable; live runs record the resolved ID returned by the SDK.
    gemini_model: str = "gemini-3.5-flash-lite"

    # Rate-limit pacing defaults calibrated conservatively below 15 RPM / 250K TPM / 500 RPD.
    gemini_rpm_limit: int = Field(default=12, ge=0)
    gemini_tpm_limit: int = Field(default=200000, ge=0)
    gemini_rpd_limit: int = Field(default=450, ge=0)

    cassette_mode: CassetteMode = "off"
    cassette_dir: Path = Path("cassettes")
    trace_dir: Path = Path("traces")

    @model_validator(mode="after")
    def _validate_provider_credentials(self) -> "HarnessSettings":
        if self.agent_provider == "gemini" and self.cassette_mode != "read_only":
            key = self.gemini_api_key.get_secret_value().strip() if self.gemini_api_key else ""
            if not key:
                raise ValueError("GEMINI_API_KEY must be set when AGENT_PROVIDER=gemini.")
        return self


def load_settings(env_file: Path | str | None = ".env") -> HarnessSettings:
    """Load settings cleanly, optionally overriding or disabling the dotenv file."""
    return HarnessSettings(_env_file=env_file)
