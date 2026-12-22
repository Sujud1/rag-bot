"""Factory: build the configured LLM provider from Settings.

Every provider implements the same LLMProvider interface (Strategy pattern),
so the rest of the code never knows which one it is talking to. Adding a
provider = one new file in rag/llm/ plus one branch here.
"""

from __future__ import annotations

from rag.config import Settings
from rag.llm.base import LLMError, LLMProvider

__all__ = ["LLMError", "LLMProvider", "get_provider"]


def get_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "gemini":
        from rag.llm.gemini import GeminiProvider

        return GeminiProvider(api_key=settings.gemini_api_key, model=settings.gemini_model)
    if settings.llm_provider in {"claude", "anthropic"}:
        from rag.llm.claude import ClaudeProvider

        return ClaudeProvider(
            api_key=settings.anthropic_api_key,
            model=settings.claude_model,
            effort=settings.claude_effort,
        )
    raise LLMError(
        f"Unknown LLM_PROVIDER '{settings.llm_provider}'. Supported: gemini, claude."
    )
