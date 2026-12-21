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
    def generate(self, system: str, prompt: str) -> str:
        """Return the model's text reply.

        system: standing instructions (role, rules) - kept separate from the
                user's content so the model treats them as higher priority.
        prompt: the actual request (here: sources + question).
        """
