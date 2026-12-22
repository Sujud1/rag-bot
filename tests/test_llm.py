"""LLM tests use a fake client, so they are free, fast and work offline.

One optional live test calls the real API:  set RUN_LIVE=1, then run pytest.
"""

import os
from types import SimpleNamespace

import pytest
from google.genai import errors

from rag.config import Settings, load_settings
from rag.llm import LLMError, get_provider
from rag.llm.gemini import GeminiProvider


class FakeModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)  # each: a reply string or an exception
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append((model, contents, config))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(text=outcome)


def make(outcomes, **kw):
    models = FakeModels(outcomes)
    sleeps = []
    provider = GeminiProvider(
        api_key="", model="m", client=SimpleNamespace(models=models), sleep=sleeps.append, **kw
    )
    return provider, models, sleeps


def api_error(code):
    return errors.APIError(code, {"error": {"code": code, "message": "x", "status": "X"}})


def test_passes_system_prompt_and_temperature():
    provider, models, _ = make(["hi"])
    assert provider.generate("be brief", "question?") == "hi"
    model, contents, config = models.calls[0]
    assert (model, contents) == ("m", "question?")
    assert config.system_instruction == "be brief" and config.temperature == 0.2


def test_retries_overload_with_exponential_backoff():
    provider, models, sleeps = make([api_error(503), api_error(429), "ok"])
    assert provider.generate("s", "p") == "ok"
    assert sleeps == [1, 2]


def test_gives_up_after_max_retries():
    provider, _, sleeps = make([api_error(503)] * 3, max_retries=2)
    with pytest.raises(LLMError, match="503"):
        provider.generate("s", "p")
    assert len(sleeps) == 2


def test_permanent_errors_are_not_retried():
    provider, models, sleeps = make([api_error(404)])
    with pytest.raises(LLMError, match="GEMINI_MODEL"):
        provider.generate("s", "p")
    assert sleeps == [] and len(models.calls) == 1


def test_empty_reply_is_an_error():
    provider, _, _ = make([None])
    with pytest.raises(LLMError, match="empty"):
        provider.generate("s", "p")


def test_missing_key_gives_helpful_error():
    with pytest.raises(LLMError, match="aistudio"):
        GeminiProvider(api_key="", model="m")


def test_factory_rejects_unknown_provider():
    with pytest.raises(LLMError, match="Unknown LLM_PROVIDER"):
        get_provider(Settings(llm_provider="nope"))


def test_settings_read_from_env_file(tmp_path, monkeypatch):
    for var in ("TOP_K", "GEMINI_MODEL", "LLM_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    env = tmp_path / ".env"
    env.write_text("TOP_K=7\nGEMINI_MODEL=some-model\nLLM_PROVIDER=Gemini\n")
    s = load_settings(env)
    assert (s.top_k, s.gemini_model, s.llm_provider) == (7, "some-model", "gemini")
    for var in ("TOP_K", "GEMINI_MODEL", "LLM_PROVIDER"):  # undo load_dotenv
        monkeypatch.delenv(var, raising=False)


@pytest.mark.skipif(os.getenv("RUN_LIVE") != "1", reason="set RUN_LIVE=1 to call the real API")
def test_live_gemini_call():
    provider = get_provider(load_settings())
    assert "ok" in provider.generate("Reply with one word.", "Say OK.").lower()


def test_json_mode_requests_json_output():
    provider, models, _ = make(['{"intent": "chat"}'])
    provider.generate("s", "p", json_mode=True)
    assert models.calls[0][2].response_mime_type == "application/json"
    provider, models, _ = make(["plain"])
    provider.generate("s", "p")
    assert models.calls[0][2].response_mime_type is None


def test_timeouts_are_retried_then_reported():
    import httpx2 as httpx

    provider, models, sleeps = make([httpx.ReadTimeout("stalled"), "ok"])
    assert provider.generate("s", "p") == "ok" and sleeps == [1]
    provider, _, _ = make([httpx.ReadTimeout("stalled")] * 4)
    with pytest.raises(LLMError, match="no response"):
        provider.generate("s", "p")


def test_real_client_has_a_request_timeout():
    provider = GeminiProvider(api_key="test-key", model="m", timeout_s=12)
    assert provider.client._api_client._http_options.timeout == 12000
    # Only our own retry loop runs (no nested SDK retries).
    assert provider.client._api_client._http_options.retry_options.attempts == 1
