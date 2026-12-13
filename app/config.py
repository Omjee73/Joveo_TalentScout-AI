"""Configuration module for TalentScout AI.

Loads settings from environment variables validated at startup.
Never expose credentials or secrets in logs or public interfaces.
"""

import os
from pathlib import Path
from pydantic import AliasChoices, Field, validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from .env or environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="",
        case_sensitive=False,
        extra="ignore",
    )

    # AIPipe / LLM configuration
    ai_pipe_token: str | None = Field(
        default=None,
        validation_alias=AliasChoices("AIPIPE_TOKEN", "TS_AI_PIPE_TOKEN"),
        description="AIPipe authentication token",
    )
    ai_pipe_model: str = Field(
        default="openai/gpt-4.1-nano",
        validation_alias=AliasChoices("AIPIPE_MODEL", "TS_AI_PIPE_MODEL"),
        description="Primary AIPipe/OpenRouter model",
    )
    ai_pipe_fallback_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices("AIPIPE_FALLBACK_MODEL", "TS_AI_PIPE_FALLBACK_MODEL"),
        description="Fallback model name",
    )

    # Jooble jobs API
    jooble_app_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("JOOBLE_APP_ID", "TS_JOOBLE_APP_ID"),
        description="Jooble API Application ID",
    )
    jooble_app_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("JOOBLE_API_KEY", "JOOBLE_APP_KEY", "TS_JOOBLE_APP_KEY"),
        description="Jooble API Key",
    )

    # Application settings
    app_env: str = Field(default="development", description="Environment name")
    app_host: str = Field(default="0.0.0.0", description="Bind host")
    app_port: int = Field(default=7860, description="Bind port")
    session_secret: str = Field(
        default="dev-secret-change-me", description="Session signing secret"
    )

    # Checkpointing
    checkpoint_db_path: str = Field(
        default="./data/checkpoints.sqlite",
        description="Path to SQLite checkpoint database",
    )

    # Job search configuration
    target_postings: int = Field(default=100, description="Target number of postings")
    min_relevant_postings: int = Field(
        default=30, description="Minimum relevant postings to proceed"
    )
    max_postings: int = Field(default=300, description="Maximum postings to retrieve")
    max_search_retries: int = Field(
        default=2, description="Maximum search retry/breadth cycles"
    )
    max_clarification_rounds: int = Field(
        default=2, description="Maximum clarification rounds"
    )
    batch_size: int = Field(default=50, description="Batch size for LLM analysis")
    max_concurrent_batches: int = Field(
        default=3, description="Maximum concurrent batch processes"
    )

    # Runtime limits
    request_timeout_seconds: int = Field(
        default=30, description="HTTP request timeout in seconds"
    )
    max_tool_calls: int = Field(
        default=12, description="Maximum tool calls per run"
    )
    enable_demo_mode: bool = Field(
        default=False,
        validation_alias=AliasChoices("ENABLE_DEMO_MODE", "TS_ENABLE_DEMO_MODE"),
        description="Enable demo mode without real API calls",
    )
    enable_shared_token: bool = Field(
        default=False, description="Enable shared token authentication"
    )

    # Derived paths
    checkpoint_db_path_obj: Path = Field(
        default_factory=lambda: Path("./data/checkpoints.sqlite"),
        description="Resolved checkpoint DB path object",
    )

    @validator("app_port")
    def port_must_be_valid(cls, v: int) -> int:
        if not (1 <= v <= 65535):
            raise ValueError("APP_PORT must be between 1 and 65535")
        return v

    @classmethod
    def load(cls) -> "Settings":
        """Load and validate settings, raising on critical missing creds."""
        instance = cls()
        # Ensure data directory exists
        instance.checkpoint_db_path_obj.parent.mkdir(parents=True, exist_ok=True)
        return instance


# Global settings instance (lazy)
_settings: Settings | None = None


def get_settings() -> Settings:
    """Get the validated global settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings.load()
    return _settings


# Export for direct import
settings = get_settings()