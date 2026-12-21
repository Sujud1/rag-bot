"""Router tests: parsing, prompt contents, and the keyword fallback."""

import pytest

from rag.conversation import (
    MAX_HISTORY_TURNS,
    Turn,
    build_router_prompt,
    detect_language,
    heuristic_route,
    parse_route,
    route_message,
)
from rag.llm import LLMError
from tests.conftest import FakeLLM


def test_parse_route_reads_all_fields():
    r = parse_route('{"intent": "question", "language": "Hebrew", "search_query": "How many students?"}', "x")
    assert (r.intent, r.language, r.search_query) == ("question", "Hebrew", "How many students?")


def test_parse_route_tolerates_code_fences():
    raw = '```json\n{"intent": "summary", "language": "English", "search_query": ""}\n```'
    assert parse_route(raw, "summarize").intent == "summary"


def test_parse_route_falls_back_on_bad_values():
    r = parse_route('{"intent": "dance", "search_query": ""}', "original message")
    assert r.intent == "question"  # unknown intent -> safest choice
    assert r.search_query == "original message"  # empty query -> user's words
    assert r.language == "English"


def test_chat_route_without_reply_becomes_question():
    assert parse_route('{"intent": "chat", "reply": ""}', "hmm").intent == "question"


def test_router_prompt_contains_docs_language_history_and_message():
    history = [Turn("user", f"q{i}") for i in range(10)] + [Turn("assistant", "x" * 2000)]
    prompt = build_router_prompt("and why?", history, ["paper.pdf"], "Generative AI is poised...")
    assert "paper.pdf" in prompt and "Generative AI is poised" in prompt
    assert "search_query MUST be in English" in prompt
    assert prompt.rstrip().endswith("Latest user message: and why?")
    assert "q0" not in prompt  # only the last turns are kept...
    assert f"q{11 - MAX_HISTORY_TURNS}" in prompt
    assert "x" * 700 not in prompt  # ...and long answers are trimmed


def test_router_is_told_when_documents_are_hebrew():
    prompt = build_router_prompt("what is it about?", [], ["doc.pdf"], "שלום עולם, זהו מסמך")
    assert "search_query MUST be in Hebrew" in prompt


@pytest.mark.parametrize(
    "text, language",
    [("How many students?", "English"), ("כמה תלמידים?", "Hebrew"), ("كم عدد الطلاب؟", "Arabic")],
)
def test_detect_language(text, language):
    assert detect_language(text) == language


@pytest.mark.parametrize(
    "message, intent",
    [
        ("hi!", "chat"),
        ("Thanks", "chat"),
        ("שלום", "chat"),
        ("Summarize the paper", "summary"),
        ("what is this file about?", "summary"),
        ("explain the paper", "summary"),
        ("סכם את המאמר", "summary"),
        ("How many students took part?", "question"),
        ("hi, how many students took part?", "question"),  # not JUST a greeting
    ],
)
def test_heuristic_route(message, intent):
    assert heuristic_route(message).intent == intent


def test_heuristic_greeting_reply_uses_users_language():
    assert "שלום" in heuristic_route("שלום").reply


def test_route_message_uses_llm_json_mode():
    llm = FakeLLM(route={"intent": "summary", "language": "English", "search_query": ""})
    assert route_message(llm, "tl;dr please", [], ["a.pdf"]).intent == "summary"
    assert llm.roles() == ["router"]


def test_route_message_falls_back_when_llm_fails():
    class Broken:
        def generate(self, system, prompt, json_mode=False):
            raise LLMError("429 rate limit")

    route = route_message(Broken(), "summarize the document", [], ["a.pdf"])
    assert route.intent == "summary"


def test_route_message_falls_back_on_invalid_json():
    class Junk:
        def generate(self, system, prompt, json_mode=False):
            return "Sure! Here is your answer."

    assert route_message(Junk(), "hello", [], ["a.pdf"]).intent == "chat"
