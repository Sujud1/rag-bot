"""Claude implementation of LLMProvider, using Anthropic's official `anthropic` SDK.

Differences from the Gemini provider, and why:

* Retries: the Anthropic SDK already retries rate limits (429), overloads
  (529), server errors (5xx) and dropped connections with exponential
  backoff. So instead of writing our own loop we just tell the client how
  many times to retry (`max_retries`).
* Temperature: current Claude models don't accept sampling parameters.
  How hard the model thinks is set with `effort` instead (low/medium/high).
* JSON mode: there is no "JSON only" switch that works without a schema,
  so we ask for JSON in the system prompt and strip code fences if the
  model adds them. parse_route() is already defensive about the rest.
* Refusals: if a safety check declines a request, the API returns
  stop_reason "refusal" instead of an error. With `fallbacks="default"` the
  API first retries on a fallback model by itself; if that also declines,
  we raise LLMError like any other failure.
"""

from __future__ import annotations

import re

from rag.llm.base import LLMError, LLMProvider

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
JSON_INSTRUCTION = (
    "\n\nRespond with exactly one JSON object and nothing else: "
    "no prose before or after it, no Markdown code fences."
)
NO_CREDENTIALS = (
    "Claude: no credentials found - run `ant auth login`, or set "
    "ANTHROPIC_API_KEY in .env (key from https://platform.claude.com)"
)
_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


class ClaudeProvider(LLMProvider):
    name = "claude"

    def __init__(
        self,
        api_key: str = "",
        model: str = DEFAULT_MODEL,
        effort: str = "medium",
        max_tokens: int = 16000,
        max_retries: int = 4,
        client=None,  # injectable for tests
    ):
        if client is None:
            import anthropic

            # An empty key means "let the SDK find credentials itself":
            # ANTHROPIC_API_KEY in the environment, or an `ant auth login`
            # profile.
            try:
                client = anthropic.Anthropic(api_key=api_key or None, max_retries=max_retries)
            except anthropic.CredentialsError as e:
                raise LLMError(NO_CREDENTIALS) from e
        self.client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens

    def generate(self, system: str, prompt: str, json_mode: bool = False) -> str:
        import anthropic

        if json_mode:
            system += JSON_INSTRUCTION
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={"effort": self.effort},
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as e:
            raise LLMError(
                "Claude: authentication failed - run `ant auth login` or set "
                "ANTHROPIC_API_KEY in .env"
            ) from e
        except anthropic.PermissionDeniedError as e:
            raise LLMError("Claude: permission denied - check your Anthropic account/key") from e
        except anthropic.NotFoundError as e:
            raise LLMError(
                f"Claude: model '{self.model}' not found - change CLAUDE_MODEL in .env"
            ) from e
        except anthropic.RateLimitError as e:
            raise LLMError("Claude: rate limit still reached after retries - wait and retry") from e
        except anthropic.BadRequestError as e:
            raise LLMError(f"Claude: bad request - {e.message}") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Claude error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Claude: could not reach the API - check your internet connection") from e
        except anthropic.CredentialsError as e:
            raise LLMError(NO_CREDENTIALS) from e

        if response.stop_reason == "refusal":
            raise LLMError("Claude declined to answer this request.")
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        if not text:
            raise LLMError(f"Claude returned an empty response (stop_reason={response.stop_reason}).")
        if json_mode:
            match = _FENCE.match(text)
            if match:
                text = match.group(1)
        return text
