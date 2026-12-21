"""Streamlit UI tests with AppTest: runs app.py headlessly, no browser.

AppTest executes the script in this process, so patching get_provider
swaps in a fake LLM and no real API calls are made.
"""

import pytest
from streamlit.testing.v1 import AppTest


class FakeLLM:
    name = "fake"

    def generate(self, system, prompt):
        return "A derangement is a permutation with no fixed points [1]."


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "no-index-yet"))
    monkeypatch.setattr("rag.pipeline.get_provider", lambda settings: FakeLLM())
    # Path is relative to this test file, not the working directory.
    at = AppTest.from_file("../app.py", default_timeout=120)
    return at.run()


def test_starts_empty_with_chat_disabled(app):
    assert not app.exception
    assert app.chat_input[0].disabled
    assert "No documents indexed yet." in [i.value for i in app.info]


def test_sample_pdf_then_question_shows_cited_answer(app):
    next(b for b in app.button if b.label == "Use sample PDF").click().run()
    assert not app.exception
    assert "chunks from 1 file(s)" in app.success[0].value

    app.chat_input[0].set_value("What is a derangement?").run()
    assert not app.exception
    texts = [m.value for m in app.markdown]
    assert any("no fixed points [1]" in t for t in texts)
    assert any("sample.pdf, page" in t for t in texts)


def test_off_topic_question_explains_llm_was_skipped(app):
    next(b for b in app.button if b.label == "Use sample PDF").click().run()
    app.chat_input[0].set_value("What is the capital of France?").run()
    assert any("LLM was not called" in c.value for c in app.caption)
