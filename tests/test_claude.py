"""ClaudeProvider tests with a fake Anthropic client: free, fast, offline.

Live test: put LLM_PROVIDER=claude in .env (plus credentials), set RUN_LIVE=1.
"""

import os
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from rag.config import Settings, load_settings
from rag.llm import LLMError, get_provider
from rag.llm.claude import FALLBACK_BETA, JSON_INSTRUCTION, ClaudeProvider


def reply(*texts, stop_reason="end_turn"):
    blocks = [SimpleNamespace(type="thinking", thinking="")]  # ignored
    blocks += [SimpleNamespace(type="text", text=t) for t in texts]
    return SimpleNamespace(content=blocks, stop_reason=stop_reason)


class FakeMessages:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def make(outcome, **kw):
    messages = FakeMessages(outcome)
    client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    return ClaudeProvider(client=client, **kw), messages


def status_error(cls, code):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("x", response=httpx2.Response(code, request=request), body=None)


def test_sends_system_prompt_model_effort_and_fallbacks():
    provider, messages = make(reply("Hello ", "world"), model="claude-opus-5-5", effort="low")
    assert provider.generate("be brief", "question?") == "Hello world"
    call = messages.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["system"] == "be brief"
    assert call["messages"] == [{"role": "user", "content": "question?"}]
    assert call["output_config"] == {"effort": "low"}
    assert call["fallbacks"] == "default" and call["betas"] == [FALLBACK_BETA]
    # Current Claude models reject sampling parameters with a 400.
    assert "temperature" not in call


def test_json_mode_asks_for_json_and_strips_code_fences():
    provider, messages = make(reply('```json\n{"intent": "chat"}\n```'))
    assert provider.generate("route", "hi", json_mode=True) == '{"intent": "chat"}'
    assert messages.calls[0]["system"] == "route" + JSON_INSTRUCTION


def test_refusal_becomes_llm_error():
    provider, _ = make(reply(stop_reason="refusal"))
    with pytest.raises(LLMError, match="declined"):
        provider.generate("s", "p")


def test_empty_reply_is_an_error():
    provider, _ = make(reply(stop_reason="max_tokens"))
    with pytest.raises(LLMError, match="empty"):
        provider.generate("s", "p")


@pytest.mark.parametrize(
    "cls, code, hint",
    [
        (anthropic.AuthenticationError, 401, "ant auth login"),
        (anthropic.NotFoundError, 404, "CLAUDE_MODEL"),
        (anthropic.RateLimitError, 429, "rate limit"),
        (anthropic.InternalServerError, 529, "529"),
    ],
)
def test_api_errors_become_helpful_llm_errors(cls, code, hint):
    provider, messages = make(status_error(cls, code))
    with pytest.raises(LLMError, match=hint):
        provider.generate("s", "p")
    # Retrying is the SDK's job (max_retries on the client), not ours.
    assert len(messages.calls) == 1


def test_client_gets_retry_setting(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    provider = ClaudeProvider(max_retries=7)
    assert provider.client.max_retries == 7


def test_factory_builds_claude_from_settings(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    provider = get_provider(Settings(llm_provider="claude", claude_model="m", claude_effort="high"))
    assert isinstance(provider, ClaudeProvider)
    assert (provider.model, provider.effort) == ("m", "high")


def test_settings_pick_the_active_model():
    assert Settings(llm_provider="claude", claude_model="c").llm_model == "c"
    assert Settings(llm_provider="gemini", gemini_model="g").llm_model == "g"


def test_claude_settings_read_from_env_file(tmp_path, monkeypatch):
    names = ("LLM_PROVIDER", "CLAUDE_MODEL", "CLAUDE_EFFORT")
    for var in names:
        monkeypatch.delenv(var, raising=False)
    env = tmp_path / ".env"
    env.write_text("LLM_PROVIDER=Claude\nCLAUDE_MODEL=claude-x\nCLAUDE_EFFORT=High\n")
    s = load_settings(env)
    assert (s.llm_provider, s.claude_model, s.claude_effort) == ("claude", "claude-x", "high")
    for var in names:  # undo load_dotenv
        monkeypatch.delenv(var, raising=False)


@pytest.mark.skipif(os.getenv("RUN_LIVE") != "1", reason="set RUN_LIVE=1 to call the real API")
def test_live_claude_call():
    settings = load_settings()
    if settings.llm_provider != "claude":
        pytest.skip("set LLM_PROVIDER=claude in .env")
    provider = get_provider(settings)
    assert "ok" in provider.generate("Reply with one word.", "Say OK.").lower()
