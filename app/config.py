"""Configuration module for TalentScout AI.

Loads settings from environment variables validated at startup.
Never expose credentials or secrets in logs or public interfaces.
"""

from pydantic import AliasChoices, Field, field_validator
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
    # Jooble jobs API
    jooble_app_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "JOOBLE_API_KEY", "JOOBLE_APP_KEY", "TS_JOOBLE_APP_KEY"
        ),
        description="Jooble API Key",
    )

    # Application settings
    app_env: str = Field(default="development", description="Environment name")
    app_host: str = Field(default="0.0.0.0", description="Bind host")
    app_port: int = Field(default=7860, description="Bind port")

    # Job search configuration
    target_postings: int = Field(default=100, description="Target number of postings")
    min_relevant_postings: int = Field(
        default=30, description="Minimum relevant postings to proceed"
    )
    max_postings: int = Field(default=300, description="Maximum postings to retrieve")
    max_search_retries: int = Field(
        default=2,
        ge=0,
        le=2,
        description="Maximum title-broadening searches after the initial search",
    )
    batch_size: int = Field(
        default=50,
        ge=1,
        le=50,
        description="Maximum postings analyzed in one AIPipe request",
    )
    max_clarification_rounds: int = Field(
        default=2, description="Maximum clarification rounds"
    )

    # Runtime limits
    request_timeout_seconds: int = Field(
        default=30, description="HTTP request timeout in seconds"
    )
    max_tool_calls: int = Field(default=12, description="Maximum tool calls per run")
    max_transport_retries: int = Field(
        default=1,
        ge=0,
        le=1,
        description="Maximum retry for transient Jooble network/server failures",
    )
    enable_demo_mode: bool = Field(
        default=False,
        validation_alias=AliasChoices("ENABLE_DEMO_MODE", "TS_ENABLE_DEMO_MODE"),
        description="Enable demo mode without real API calls",
    )

    @field_validator("app_port")
    @classmethod
    def port_must_be_valid(cls, value: int) -> int:
        if not (1 <= value <= 65535):
            raise ValueError("APP_PORT must be between 1 and 65535")
        return value

    @classmethod
    def load(cls) -> "Settings":
        """Load and validate settings."""
        return cls()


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
