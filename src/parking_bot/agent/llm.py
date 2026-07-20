"""Chat model factory.

Thinking is off by default for the interactive assistant. The tasks it performs -- routing a
question to a tool, reading back four reservation fields, grounding an answer in four retrieved
chunks -- are not reasoning-heavy, and this is a latency-measured chat surface. Set
``LLM_THINKING=adaptive`` to turn it on for a harder workload.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from parking_bot.config import get_settings


class MissingApiKeyError(RuntimeError):
    """Raised when the assistant is asked to run without ANTHROPIC_API_KEY set."""


@lru_cache(maxsize=4)
def get_chat_model(
    model: str | None = None,
    *,
    temperature: float | None = None,
    thinking: str | None = None,
):
    """Return a cached ``ChatAnthropic`` bound to the configured model.

    ``temperature`` is accepted but ignored on models that no longer take sampling
    parameters -- it is here so callers written against older models do not break.
    """
    settings = get_settings()
    if not settings.anthropic_api_key:
        raise MissingApiKeyError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    from langchain_anthropic import ChatAnthropic

    kwargs: dict[str, Any] = {
        "model": model or settings.llm_model,
        "max_tokens": settings.llm_max_tokens,
        "api_key": settings.anthropic_api_key,
        "timeout": 60,
        "max_retries": 2,
    }

    mode = thinking if thinking is not None else settings.llm_thinking
    if mode == "adaptive":
        kwargs["thinking"] = {"type": "adaptive"}
        kwargs["model_kwargs"] = {"output_config": {"effort": settings.llm_effort}}

    return ChatAnthropic(**kwargs)
