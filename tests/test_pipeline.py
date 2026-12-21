"""Pipeline tests: real retrieval on the sample PDF, fake LLM (no API calls)."""

import pytest

from rag.chunker import Chunk
from rag.config import Settings
from rag.pipeline import Answer, RAGPipeline
from rag.prompts import NOT_FOUND, SYSTEM_PROMPT, build_prompt
from rag.vector_store import SearchResult


class FakeLLM:
    name = "fake"

    def __init__(self, reply="PIE counts unions [1]."):
        self.reply = reply
        self.calls = []

    def generate(self, system, prompt):
        self.calls.append((system, prompt))
        return self.reply


@pytest.fixture
def pipeline(tmp_path, embedder):
    return RAGPipeline(Settings(index_dir=tmp_path / "index"), embedder=embedder, llm=FakeLLM())


def result(text, page, score=0.5):
    return SearchResult(Chunk(text, "a.pdf", page, 0), score)


def test_prompt_numbers_sources_with_file_and_page():
    prompt = build_prompt("Why?", [result("alpha", 3), result("beta", 5)])
    assert '<source id="1" file="a.pdf" page="3">\nalpha\n</source>' in prompt
    assert '<source id="2" file="a.pdf" page="5">' in prompt
    assert prompt.endswith("Question: Why?")
    assert NOT_FOUND in SYSTEM_PROMPT


def test_cited_sources_are_parsed_from_answer():
    sources = [result("a", 1), result("b", 2), result("c", 3)]
    ans = Answer("First [3], then [1][3]. Ignore [9].", sources)
    assert [(n, s.chunk.page_num) for n, s in ans.cited_sources] == [(1, 1), (3, 3)]


def test_ask_before_ingest_raises(pipeline):
    with pytest.raises(RuntimeError, match="Ingest"):
        pipeline.ask("anything")


def test_ingest_then_ask_sends_relevant_sources_to_llm(pipeline):
    assert pipeline.ingest(["data/sample.pdf"]) > 0
    answer = pipeline.ask("What are the Bonferroni inequalities?")
    assert answer.used_llm and answer.text == "PIE counts unions [1]."
    system, prompt = pipeline.llm.calls[0]
    assert system == SYSTEM_PROMPT
    assert "Bonferroni" in prompt and 'page="4"' in prompt
    assert answer.sources[0].chunk.page_num == 4


def test_off_topic_question_skips_the_llm(pipeline):
    pipeline.ingest(["data/sample.pdf"], save=False)
    answer = pipeline.ask("What is the capital of France?")
    assert answer.text == NOT_FOUND and not answer.used_llm
    assert pipeline.llm.calls == []


def test_saved_index_is_reloaded_by_a_new_pipeline(pipeline, embedder):
    n = pipeline.ingest(["data/sample.pdf"])
    fresh = RAGPipeline(pipeline.settings, embedder=embedder, llm=FakeLLM())
    assert fresh.load_index() and len(fresh.store) == n


def test_index_from_another_embedding_model_is_rejected(pipeline, embedder):
    pipeline.ingest(["data/sample.pdf"])
    pipeline.store.model_name = "some-other-model"
    pipeline.store.save(pipeline.settings.index_dir)
    fresh = RAGPipeline(pipeline.settings, embedder=embedder, llm=FakeLLM())
    with pytest.raises(ValueError, match="Re-run ingest"):
        fresh.load_index()


def test_load_index_without_index_returns_false(pipeline):
    assert pipeline.load_index() is False
