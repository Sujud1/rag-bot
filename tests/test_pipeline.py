"""Pipeline tests: real retrieval on the sample PDF, fake LLM (no API calls)."""

import pytest

from rag.chunker import Chunk
from rag.config import Settings
from rag.conversation import Turn
from rag.pipeline import Answer, RAGPipeline
from rag.prompts import NOT_FOUND, SYSTEM_PROMPT, build_prompt, not_found
from rag.vector_store import SearchResult
from tests.conftest import FakeLLM


@pytest.fixture
def make(tmp_path, embedder):
    def make(llm=None, **settings):
        s = Settings(index_dir=tmp_path / "index", **settings)
        return RAGPipeline(s, embedder=embedder, llm=llm or FakeLLM())
    return make


@pytest.fixture
def pipeline(make, sample_store):
    p = make()
    p.store = sample_store  # reuse the session's index: fast
    return p


def result(text, page, score=0.5):
    return SearchResult(Chunk(text, "a.pdf", page, 0), score)


# ---------- prompt ----------

def test_prompt_numbers_sources_and_asks_for_language_and_citations():
    prompt = build_prompt("Why?", [result("alpha", 3), result("beta", 5)], "Hebrew")
    assert '<source id="1" file="a.pdf" page="3">\nalpha\n</source>' in prompt
    assert '<source id="2" file="a.pdf" page="5">' in prompt
    assert "Question: Why?" in prompt
    assert prompt.endswith("Answer in Hebrew, and cite the sources like [1] after each claim.")


def test_prompt_keeps_users_original_words_when_rewritten():
    prompt = build_prompt("Why did exam grades drop?", [result("a", 1)], original_message="and why?")
    assert "The user's exact message was: and why?" in prompt


def test_system_prompt_allows_partial_answers():
    assert "answer only part of the question" in SYSTEM_PROMPT
    assert "say clearly which part" in SYSTEM_PROMPT


def test_not_found_is_translated():
    assert not_found("Hebrew") != NOT_FOUND and not_found("Klingon") == NOT_FOUND


# ---------- citations ----------

@pytest.mark.parametrize(
    "text, expected",
    [("First [3], then [1][3].", [1, 3]), ("Both [1, 2].", [1, 2]), ("Out of range [9], [n! / e]", [])],
)
def test_cited_sources_formats(text, expected):
    sources = [result("a", 1), result("b", 2), result("c", 3)]
    assert [n for n, _ in Answer(text, sources).cited_sources] == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Intro [p. 1]. Both [p. 2, p. 4]. Not a page [3].", [1, 2, 4]),
        ("List [p. 1, 4, 9].", [1, 4, 9]),  # seen in real Gemini output
        ("Range [p. 4, 5-6].", [4, 5, 6]),  # seen in real Gemini output
        ("File [paper2024.pdf p. 7].", [7]),  # digits in the file name ignored
    ],
)
def test_cited_pages_formats(text, expected):
    assert Answer(text, kind="summary").cited_pages == expected


# ---------- questions ----------

def test_ask_before_ingest_raises(make):
    with pytest.raises(RuntimeError, match="Ingest"):
        make().ask("anything")


def test_question_is_routed_then_answered_from_relevant_sources(pipeline):
    answer = pipeline.ask("What are the Bonferroni inequalities?")
    assert pipeline.llm.roles() == ["router", "answer"]
    assert answer.kind == "answer" and answer.text == "A derangement has no fixed points [1]."
    _, system, prompt = pipeline.llm.calls[1]
    assert system == SYSTEM_PROMPT and "Bonferroni" in prompt and 'page="4"' in prompt
    assert answer.sources[0].chunk.page_num == 4


def test_off_topic_question_never_reaches_the_answer_step(pipeline):
    answer = pipeline.ask("What is the capital of France?")
    assert answer.kind == "not_found" and answer.text == NOT_FOUND
    assert pipeline.llm.roles() == ["router"]  # routed, but no answer call


def test_not_found_is_in_the_users_language(make, sample_store):
    llm = FakeLLM(route={"intent": "question", "language": "Hebrew", "search_query": "capital of France"})
    p = make(llm)
    p.store = sample_store
    assert p.ask("מה בירת צרפת?").text == not_found("Hebrew")


def test_rewritten_query_and_original_are_both_searched(make, sample_store):
    # The router rewrites a vague follow-up into a standalone question.
    llm = FakeLLM(route={"intent": "question", "language": "English",
                         "search_query": "What are the Bonferroni inequalities?"})
    p = make(llm)
    p.store = sample_store
    answer = p.ask("and what about those inequalities?", [Turn("user", "Tell me about Bonferroni")])
    assert answer.route.search_query == "What are the Bonferroni inequalities?"
    assert any(s.chunk.page_num == 4 for s in answer.sources)
    prompt = llm.calls[-1][2]
    assert "The user's exact message was: and what about those inequalities?" in prompt


def test_history_is_given_to_the_router(pipeline):
    history = [Turn("user", "What is a derangement?"), Turn("assistant", "A permutation with no fixed points [1].")]
    pipeline.ask("and how many are there?", history)
    router_prompt = pipeline.llm.calls[0][2]
    assert "USER: What is a derangement?" in router_prompt
    assert "ASSISTANT: A permutation with no fixed points" in router_prompt


# ---------- chat and summary ----------

def test_greeting_gets_a_reply_without_retrieval(pipeline):
    pipeline._llm = FakeLLM(route={"intent": "chat", "language": "English", "reply": "Hi! Ask me anything."})
    answer = pipeline.ask("hello")
    assert answer.kind == "chat" and answer.text == "Hi! Ask me anything."
    assert answer.sources == [] and pipeline.llm.roles() == ["router"]


def test_summary_uses_map_reduce_over_all_chunks_and_caches_map_step(pipeline):
    pipeline._llm = FakeLLM(route={"intent": "summary", "language": "Hebrew", "search_query": ""})
    first = pipeline.ask("explain the file")
    assert first.kind == "summary" and first.cited_pages == [1, 4, 6]
    roles = pipeline.llm.roles()
    assert roles[0] == "router" and roles[-1] == "reduce" and roles.count("map") >= 2
    assert "Write the summary in Hebrew." in pipeline.llm.calls[-1][2]

    n_calls = len(pipeline.llm.calls)
    pipeline.ask("summarize it again")
    assert pipeline.llm.roles()[n_calls:] == ["router", "reduce"]  # no new map calls


# ---------- index, thresholds ----------

def test_ingest_calibrates_threshold_and_reloads(make, embedder):
    p = make()
    n = p.ingest(["data/sample.pdf"])
    assert 0.15 <= p.min_score <= 0.45
    fresh = make()
    assert fresh.load_index() and len(fresh.store) == n
    assert fresh.min_score == p.min_score


def test_explicit_min_score_overrides_calibration(make, sample_store):
    p = make(min_score=0.99)
    p.store = sample_store
    assert p.min_score == 0.99
    assert p.ask("What are the Bonferroni inequalities?").kind == "not_found"


def test_index_from_another_embedding_model_is_rejected(make):
    p = make()
    p.ingest(["data/sample.pdf"])
    p.store.model_name = "some-other-model"
    p.store.save(p.settings.index_dir)
    with pytest.raises(ValueError, match="Re-run ingest"):
        make().load_index()


def test_load_index_without_index_returns_false(make):
    assert make().load_index() is False
