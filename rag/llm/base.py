"""Step 6: the one interface every LLM provider must implement.

The rest of the app only ever calls `provider.generate(system, prompt)`.
It never imports Gemini (or Claude) directly. This is the Strategy pattern:
swapping providers means writing one new class, not editing the pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class LLMError(RuntimeError):
    """A provider failed in a way the user should see (bad key, quota, ...)."""


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def generate(self, system: str, prompt: str, json_mode: bool = False) -> str:
        """Return the model's text reply.

        system: standing instructions (role, rules) - kept separate from the
                user's content so the model treats them as higher priority.
        prompt: the actual request (here: sources + question).
        json_mode: ask the provider to return a JSON object only (used by the
                   message router). Callers still parse defensively.
        """
