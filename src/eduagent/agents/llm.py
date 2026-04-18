"""LLM client wrapper for EduAgent."""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from eduagent.config import Settings, get_settings


def get_llm(
    *,
    model: str | None = None,
    temperature: float | None = None,
    streaming: bool = True,
    settings: Settings | None = None,
) -> ChatOpenAI:
    """Return a configured ChatOpenAI instance.

    Parameters can be overridden per-call; defaults come from Settings
    (environment variables / .env file).
    """
    s = settings or get_settings()

    if not s.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. "
            "Add it to your .env file or export it as an environment variable."
        )

    return ChatOpenAI(
        model=model or s.model,
        temperature=temperature if temperature is not None else s.temperature,
        streaming=streaming,
        api_key=s.openai_api_key,
    )
