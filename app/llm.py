"""AIPipe / OpenRouter LLM gateway for TalentScout AI.

Provides a centralized ChatOpenAI instance configured to use the AIPipe
gateway (OpenRouter-compatible endpoint). All LLM-powered features go
through this module.

Environment (via .env or environment variables):
  AIPIPE_TOKEN    — AIPipe authentication token (MANDATORY for live mode)
  AIPIPE_MODEL    — Primary model name (default: openai/gpt-4.1-nano)

Safety:
  - Raises informative error if AIPIPE_TOKEN is not set.
  - Uses temperature=0 for deterministic tool-calling scenarios.
  - Never exposes credentials in logs or public interfaces.
"""

from langchain_openai import ChatOpenAI


def get_llm() -> ChatOpenAI:
    """Return a ChatOpenAI instance configured for the AIPipe gateway."""
    return build_llm()


def build_llm(model: str | None = None) -> ChatOpenAI:
    """Build the configured AIPipe client using validated application settings."""
    from app.config import get_settings

    settings = get_settings()
    token = settings.ai_pipe_token
    if not token:
        raise ValueError("AIPIPE_TOKEN is not configured.")

    return ChatOpenAI(
        model=model or settings.ai_pipe_model,
        api_key=token,
        base_url="https://aipipe.org/openrouter/v1",
        temperature=0,
        timeout=settings.request_timeout_seconds,
        max_retries=2,
    )
