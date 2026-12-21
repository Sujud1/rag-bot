import pytest

import cli
from rag.config import Settings
from rag.llm import LLMError
from rag.pipeline import RAGPipeline
from tests.conftest import FakeLLM


@pytest.fixture
def make_pipeline(tmp_path, embedder):
    def make(llm=None):
        settings = Settings(index_dir=tmp_path / "index")
        return RAGPipeline(settings, embedder=embedder, llm=llm or FakeLLM())
    return make


def test_expand_paths_accepts_folder_and_wildcard():
    assert cli.expand_paths(["data/sample.pdf"])[0].name == "sample.pdf"
    assert cli.expand_paths(["data"]) == cli.expand_paths(["data/*.pdf"])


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
    assert "Sources:\n  [1] sample.pdf, page" in out


def test_answer_without_citations_lists_passages_consulted(make_pipeline, capsys):
    cli.main(["ingest", "data/sample.pdf"], pipeline=make_pipeline())
    cli.main(["ask", "What is a derangement?"], pipeline=make_pipeline(FakeLLM(reply="No citation here.")))
    assert "Passages consulted:" in capsys.readouterr().out


def test_summary_shows_cited_pages(make_pipeline, capsys):
    cli.main(["ingest", "data/sample.pdf"], pipeline=make_pipeline())
    llm = FakeLLM(route={"intent": "summary", "language": "English", "search_query": ""})
    cli.main(["ask", "summarize"], pipeline=make_pipeline(llm))
    assert "pages cited: 1, 4, 6" in capsys.readouterr().out


def test_chat_remembers_history_and_survives_llm_error(make_pipeline, capsys, monkeypatch):
    cli.main(["ingest", "data"], pipeline=make_pipeline())
    inputs = iter(["What is a derangement?", "", "and how many are there?", "exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    llm = FakeLLM()
    assert cli.main(["chat"], pipeline=make_pipeline(llm)) == 0
    # The second question's router call saw the first exchange.
    router_prompts = [c[2] for c in llm.calls if c[0] == "router"]
    assert "USER: What is a derangement?" in router_prompts[1]

    inputs = iter(["What is a derangement?", "exit"])
    llm = FakeLLM(error=LLMError("Gemini error 429: rate limit"))
    assert cli.main(["chat"], pipeline=make_pipeline(llm)) == 0
    assert "[error] Gemini error 429" in capsys.readouterr().out


def test_search_command_shows_scores_and_threshold(make_pipeline, capsys):
    cli.main(["ingest", "data/sample.pdf"], pipeline=make_pipeline())
    llm = FakeLLM()
    cli.main(["search", "What are the Bonferroni inequalities?"], pipeline=make_pipeline(llm))
    out = capsys.readouterr().out
    assert "relevance threshold:" in out and "sample.pdf p.4" in out
    assert llm.calls == []  # retrieval only: no LLM


def test_inspect_command_prints_page_text(capsys):
    cli.main(["inspect", "data/sample.pdf", "--page", "1"])
    out = capsys.readouterr().out
    assert "page 1" in out and "inclusion–exclusion principle" in out
    with pytest.raises(SystemExit, match="Page 99"):
        cli.main(["inspect", "data/sample.pdf", "--page", "99"])
