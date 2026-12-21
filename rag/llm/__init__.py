"""Factory: build the configured LLM provider from Settings.

To add Claude later: write rag/llm/claude.py with a `ClaudeProvider(LLMProvider)`
class (using the `anthropic` SDK), then add a branch here. Nothing else changes.
"""

from __future__ import annotations

from rag.config import Settings
from rag.llm.base import LLMError, LLMProvider

__all__ = ["LLMError", "LLMProvider", "get_provider"]


def get_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "gemini":
        from rag.llm.gemini import GeminiProvider

        return GeminiProvider(api_key=settings.gemini_api_key, model=settings.gemini_model)
    raise LLMError(
        f"Unknown LLM_PROVIDER '{settings.llm_provider}'. Supported: gemini. "
        "(See rag/llm/__init__.py for how to add another provider.)"
    )
