import pytest

import cli
from rag.config import Settings
from rag.llm import LLMError
from rag.pipeline import RAGPipeline


class FakeLLM:
    name = "fake"

    def __init__(self, reply="A derangement has no fixed points [1].", error=None):
        self.reply, self.error = reply, error

    def generate(self, system, prompt):
        if self.error:
            raise self.error
        return self.reply


@pytest.fixture
def make_pipeline(tmp_path, embedder):
    def make(llm=None):
        settings = Settings(index_dir=tmp_path / "index")
        return RAGPipeline(settings, embedder=embedder, llm=llm or FakeLLM())
    return make


def test_expand_paths_accepts_folder_and_wildcard():
    assert cli.expand_paths(["data"]) == cli.expand_paths(["data/*.pdf"])
    assert cli.expand_paths(["data/sample.pdf"])[0].name == "sample.pdf"


def test_expand_paths_rejects_missing_file():
    with pytest.raises(SystemExit, match="not found"):
        cli.expand_paths(["nope.pdf"])


def test_ask_without_index_tells_user_to_ingest(make_pipeline):
    with pytest.raises(SystemExit, match="ingest"):
        cli.main(["ask", "hi"], pipeline=make_pipeline())


def test_ingest_then_ask_prints_answer_and_sources(make_pipeline, capsys):
    assert cli.main(["ingest", "data/sample.pdf"], pipeline=make_pipeline()) == 0
    assert "chunks saved" in capsys.readouterr().out

    cli.main(["ask", "What is a derangement?"], pipeline=make_pipeline())
    out = capsys.readouterr().out
    assert "no fixed points [1]" in out
    assert "[1] sample.pdf, page" in out


def test_chat_loop_survives_llm_error_and_exits(make_pipeline, capsys, monkeypatch):
    cli.main(["ingest", "data"], pipeline=make_pipeline())
    inputs = iter(["What is a derangement?", "", "exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    llm = FakeLLM(error=LLMError("Gemini error 429: rate limit"))
    assert cli.main(["chat"], pipeline=make_pipeline(llm)) == 0
    assert "[error] Gemini error 429" in capsys.readouterr().out
