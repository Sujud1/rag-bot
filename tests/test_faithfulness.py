"""Automatic answer checking (faithfulness), with a fake judge."""

import json

import pytest

import cli
from rag.answer_eval import evaluate_answers
from rag.chunker import Chunk
from rag.config import Settings
from rag.faithfulness import (
    JUDGE_SYSTEM,
    FaithfulnessReport,
    build_judge_prompt,
    check_answer,
    split_claims,
)
from rag.llm import LLMError
from rag.pipeline import RAGPipeline
from rag.vector_store import SearchResult
from tests.conftest import FakeLLM


def sources(n=2):
    return [SearchResult(Chunk(f"passage {i}", "doc.pdf", i, i), 0.6) for i in range(1, n + 1)]


class JudgeOnly:
    """A judge that returns a fixed raw reply and records its prompts."""

    def __init__(self, raw):
        self.raw, self.calls = raw, []

    def generate(self, system, prompt, json_mode=False):
        self.calls.append((system, prompt, json_mode))
        if isinstance(self.raw, Exception):
            raise self.raw
        return self.raw


# ---------- splitting answers into claims ----------
def test_splits_sentences_and_bullets_with_their_citations():
    claims = split_claims(
        "Students improved by 48% [1]. Exam scores fell [2][3].\n"
        "Key findings:\n"
        "- GPT Tutor had guardrails [1, 3]\n"
        "* Nothing about costs is in the documents."
    )
    assert [(c.text.split()[0], c.cited) for c in claims] == [
        ("Students", [1]), ("Exam", [2, 3]), ("GPT", [1, 3]), ("Nothing", []),
    ]  # the heading "Key findings:" is not a claim


def test_citation_after_the_full_stop_belongs_to_the_sentence():
    claims = split_claims("The study had 1,000 students. [2] It ran in Turkey [1].")
    assert [c.cited for c in claims] == [[2], [1]]


# ---------- the judge ----------
def test_judge_sees_numbered_sources_and_claims_with_their_citations():
    judge = JudgeOnly(json.dumps({"claims": [{"id": 1, "verdict": "supported"}]}))
    check_answer(judge, "A derangement has no fixed points [2].", sources())
    system, prompt, json_mode = judge.calls[0]
    assert system == JUDGE_SYSTEM and json_mode
    assert '<source id="2" file="doc.pdf" page="2">' in prompt
    assert "1. A derangement has no fixed points.  (cites: [2])" in prompt


def test_score_counts_partial_as_half_and_ignores_non_claims():
    raw = json.dumps({"claims": [
        {"id": 1, "verdict": "supported"}, {"id": 2, "verdict": "partial", "reason": "number changed"},
        {"id": 3, "verdict": "unsupported"}, {"id": 4, "verdict": "no_claim"},
    ]})
    report = check_answer(JudgeOnly(raw), "One fact [1]. Two facts [2]. Three facts [1]. "
                          "The documents do not cover costs.", sources())
    assert report.judged and report.score == pytest.approx(1.5 / 3)
    assert [c.verdict for c in report.problems] == ["partial", "unsupported"]
    assert report.summary() == "1/3 claims supported by the sources (1 partly, 1 unsupported)"


def test_invalid_citations_are_flagged_without_an_llm():
    report = check_answer(None, "Fact one is here [1]. Fact two is here [7].", sources(2))
    assert not report.judged and report.score is None
    assert [c.bad_citations for c in report.claims] == [[], [7]]
    assert len(report.problems) == 1


def test_claims_the_judge_skips_count_as_unsupported():
    raw = json.dumps({"claims": [{"id": 1, "verdict": "supported"}]})
    report = check_answer(JudgeOnly(raw), "Fact one is here [1]. Fact two is here [2].", sources())
    assert [c.verdict for c in report.claims] == ["supported", "unsupported"]


@pytest.mark.parametrize("raw", ["not json", '{"claims": [{"id": 1, "verdict": "great"}]}',
                                 LLMError("rate limit")])
def test_broken_judge_means_unchecked_not_crash(raw):
    report = check_answer(JudgeOnly(raw), "Fact one is here [1].", sources())
    assert not report.judged and report.score is None
    assert report.summary() == "Answer check unavailable."


def test_judge_reply_wrapped_in_prose_is_still_parsed():
    raw = 'Here you go: {"claims": [{"id": 1, "verdict": "supported"}]} Done.'
    assert check_answer(JudgeOnly(raw), "Fact one is here [1].", sources()).score == 1.0


def test_answer_with_no_factual_claims_scores_full():
    raw = json.dumps({"claims": [{"id": 1, "verdict": "no_claim"}]})
    assert check_answer(JudgeOnly(raw), "The documents don't cover that.", sources()).score == 1.0


def test_judge_prompt_marks_uncited_claims():
    claims = split_claims("Unsupported idea stated here.")
    assert "(cites: none)" in build_judge_prompt(claims, sources())


# ---------- pipeline, CLI and eval ----------
@pytest.fixture
def pipeline(sample_store, embedder):
    def make(llm, **settings):
        p = RAGPipeline(settings=Settings(**settings), embedder=embedder, llm=llm)
        p.store = sample_store
        return p
    return make


def test_check_is_off_by_default(pipeline):
    llm = FakeLLM()
    answer = pipeline(llm).ask("What is a derangement?")
    assert answer.check is None and "judge" not in llm.roles()


def test_check_runs_after_an_answer_when_enabled(pipeline):
    llm = FakeLLM(reply="A derangement has no fixed points [1]. It was named by Euler [2].",
                  verdicts=["supported", "unsupported"])
    answer = pipeline(llm, check_answers=True).ask("What is a derangement?")
    assert llm.roles() == ["router", "answer", "judge"]
    assert isinstance(answer.check, FaithfulnessReport)
    assert answer.check.score == 0.5 and len(answer.check.problems) == 1


def test_check_is_skipped_for_chat_and_not_found(pipeline):
    llm = FakeLLM(route={"intent": "chat", "language": "English", "reply": "Hi!"})
    assert pipeline(llm).ask("hello", check=True).check is None
    llm = FakeLLM()
    p = pipeline(llm, min_score=0.99)  # nothing passes: not found, no LLM answer
    assert p.ask("What is a derangement?", check=True).check is None
    assert "judge" not in llm.roles()


def test_cli_check_flag_prints_the_verdict(pipeline, capsys, monkeypatch):
    llm = FakeLLM(reply="A derangement has no fixed points [1]. It was named by Euler [1].",
                  verdicts=["supported", "unsupported"])
    p = pipeline(llm)
    monkeypatch.setattr(p, "load_index", lambda: True)
    assert cli.main(["ask", "What is a derangement?", "--check"], pipeline=p) == 0
    out = capsys.readouterr().out
    assert "Check: 1/2 claims supported by the sources (1 unsupported)" in out
    assert "! unsupported: It was named by Euler" in out


def test_answer_eval_aggregates(pipeline):
    llm = FakeLLM(reply="Fact one is here [1]. Fact two is here [2].", verdicts=["supported", "partial"])
    report = evaluate_answers(pipeline(llm), ["What is a derangement?", "What are rook polynomials?"])
    assert len(report.answered) == 2
    assert report.faithfulness == pytest.approx(0.75)
    assert report.fully_faithful == 0.0 and report.cited_rate == 1.0


def test_answer_eval_records_llm_errors_and_continues(pipeline):
    llm = FakeLLM(error=LLMError("429 rate limit"))
    report = evaluate_answers(pipeline(llm), ["What is a derangement?", "What are rook polynomials?"])
    assert [r.error for r in report.results] == ["429 rate limit"] * 2
    assert report.answered == [] and report.faithfulness is None
