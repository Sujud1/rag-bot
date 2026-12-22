"""Streamlit UI tests with AppTest: runs app.py headlessly, no browser.

AppTest executes the script in this process, so patching get_provider
swaps in a fake LLM and no real API calls are made.
"""

import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import FakeLLM


@pytest.fixture
def start(tmp_path, monkeypatch):
    def start(llm=None):
        llm = llm or FakeLLM()
        monkeypatch.setenv("INDEX_DIR", str(tmp_path / "no-index-yet"))
        monkeypatch.setattr("rag.pipeline.get_provider", lambda settings: llm)
        # Path is relative to this test file, not the working directory.
        at = AppTest.from_file("../app.py", default_timeout=120).run()
        return at, llm
    return start


def toggle(at, label):
    return next(t for t in at.toggle if t.label == label)


def use_sample(at):
    next(b for b in at.button if b.label == "Use sample PDF").click().run()
    assert not at.exception


def test_starts_empty_with_chat_disabled(start):
    at, _ = start()
    assert not at.exception
    assert at.chat_input[0].disabled
    assert "No documents indexed yet." in [i.value for i in at.info]


def test_question_shows_cited_answer_and_followup_gets_history(start):
    at, llm = start()
    use_sample(at)
    assert "chunks from 1 file(s)" in at.success[0].value

    at.chat_input[0].set_value("What is a derangement?").run()
    assert not at.exception
    texts = [m.value for m in at.markdown]
    assert any("no fixed points [1]" in t for t in texts)
    assert any("sample.pdf, page" in t for t in texts)

    at.chat_input[0].set_value("and how many are there?").run()
    router_prompts = [c[2] for c in llm.calls if c[0] == "router"]
    assert "USER: What is a derangement?" in router_prompts[-1]
    assert "ASSISTANT: A derangement has no fixed points [1]." in router_prompts[-1]


def test_off_topic_question_explains_llm_was_skipped(start):
    at, _ = start()
    use_sample(at)
    at.chat_input[0].set_value("What is the capital of France?").run()
    assert any("LLM was not asked to answer" in c.value for c in at.caption)


def test_summary_request_shows_pages_cited(start):
    at, _ = start(FakeLLM(route={"intent": "summary", "language": "English", "search_query": ""}))
    use_sample(at)
    at.chat_input[0].set_value("explain the file").run()
    assert not at.exception
    assert any("pages cited: 1, 4, 6" in c.value for c in at.caption)


def test_answer_check_toggle_shows_verdicts(start):
    llm = FakeLLM(reply="A derangement has no fixed points [1]. Euler named it [1].",
                  verdicts=["supported", "unsupported"])
    at, _ = start(llm)
    use_sample(at)
    toggle(at, "Check answers automatically").set_value(True).run()
    at.chat_input[0].set_value("What is a derangement?").run()
    assert not at.exception
    assert "judge" in llm.roles()
    assert any("1/2 claims supported" in w.value for w in at.warning)


def test_sidebar_shows_hybrid_search_and_answer_check(start):
    at, llm = start()
    use_sample(at)
    labels = [t.label for t in at.toggle]
    assert "Hybrid search (meaning + keywords)" in labels
    assert "Check answers automatically" in labels
    assert any("bibliography chunks left out" in c.value for c in at.caption)
    weight = next(s for s in at.slider if s.label == "Keyword (BM25) weight")
    assert weight.value == pytest.approx(0.15)

    toggle(at, "Hybrid search (meaning + keywords)").set_value(False).run()
    assert not any(s.label == "Keyword (BM25) weight" for s in at.slider)
    at.chat_input[0].set_value("What is a derangement?").run()
    assert not at.exception
