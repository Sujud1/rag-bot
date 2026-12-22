"""Gemini implementation of LLMProvider, using Google's `google-genai` SDK."""

from __future__ import annotations

import time
from typing import Callable

import httpx2 as httpx  # the HTTP library google-genai uses

from rag.llm.base import LLMError, LLMProvider

# HTTP codes worth retrying: rate limit (429) and temporary server trouble.
# Anything else (bad key 400/403, unknown model 404) will fail again, so we
# report it immediately instead of wasting time.
RETRYABLE = {429, 500, 502, 503, 504}


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.2,
        max_retries: int = 3,
        timeout_s: float = 60.0,
        client=None,  # injectable for tests
        sleep: Callable[[float], None] = time.sleep,  # injectable for tests
    ):
        if not api_key and client is None:
            raise LLMError(
                "GEMINI_API_KEY is not set. Get a free key at "
                "https://aistudio.google.com/apikey and put it in .env"
            )
        if client is None:
            from google import genai
            from google.genai import types

            # Without a timeout the SDK waits FOREVER on a stalled connection.
            # And the SDK has its own retry loop (5 attempts, up to 60 s apart)
            # which, nested inside ours, turned one bad request into ~40 min.
            # So: a timeout, and attempts=1 so that OUR loop is the only one.
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=int(timeout_s * 1000),
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        self.client = client
        self.model = model
        # Low temperature = less random word choice. For answering from
        # sources we want faithful and repeatable, not creative.
        self.temperature = temperature
        self.max_retries = max_retries
        self._sleep = sleep

    def generate(self, system: str, prompt: str, json_mode: bool = False) -> str:
        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature,
            # JSON mode makes Gemini emit syntactically valid JSON only.
            response_mime_type="application/json" if json_mode else None,
        )
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model, contents=prompt, config=config
                )
                break
            except errors.APIError as e:
                if e.code in RETRYABLE and attempt < self.max_retries:
                    # Exponential backoff: wait 1s, 2s, 4s... so we don't
                    # hammer a server that is already overloaded.
                    self._sleep(2**attempt)
                    continue
                raise LLMError(self._explain(e)) from e
            except (httpx.TimeoutException, httpx.NetworkError) as e:
                # A stalled or dropped connection: worth retrying, like a 503.
                if attempt < self.max_retries:
                    self._sleep(2**attempt)
                    continue
                raise LLMError("Gemini: no response from the API (timeout or network error) - retry shortly") from e

        text = (response.text or "").strip()
        if not text:
            raise LLMError("Gemini returned an empty response (it may have been blocked).")
        return text

    def _explain(self, e) -> str:
        hints = {
            400: "bad request - is GEMINI_API_KEY valid?",
            403: "permission denied - check GEMINI_API_KEY",
            404: f"model '{self.model}' not available - change GEMINI_MODEL in .env",
            429: "free-tier rate limit reached - wait a minute and retry",
            503: "the model is overloaded right now - retry shortly or pick another GEMINI_MODEL",
        }
        return f"Gemini error {e.code}: {hints.get(e.code, getattr(e, 'message', '') or str(e))}"
