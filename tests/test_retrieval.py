"""Regression tests for retrieval quality, one per eval file.

If a change to cleaning, chunking or embedding makes search worse, these
fail - before anyone notices bad answers from the chatbot. Questions are
searched as written (no LLM rewriting), so the tests are free and offline;
the chatbot's rewriting only improves on these numbers.
"""

import pytest

from rag.config import PROJECT_ROOT
from rag.indexer import build_index
from rag.retrieval_eval import evaluate, load_eval

SAMPLE = load_eval(PROJECT_ROOT / "evals" / "retrieval_questions.json")
PAPER = load_eval(PROJECT_ROOT / "evals" / "bastani_questions.json")

needs_paper = pytest.mark.skipif(
    not PAPER["pdf_path"].exists(),
    reason="paper PDF not in repo (license); see evals/bastani_questions.json",
)


def test_sample_retrieval_quality(sample_store, embedder):
    report = evaluate(sample_store, embedder, SAMPLE["questions"], k=4)
    assert report.hit_rate >= 0.9
    assert report.mrr >= 0.8
    assert report.pass_rate == 1.0  # no real question is cut by the threshold


@needs_paper
def test_paper_retrieval_quality(embedder):
    # Includes the two questions from the bug report:
    # "What method does the paper propose?" / "What are the main results?"
    store = build_index([PAPER["pdf_path"]], embedder)
    report = evaluate(store, embedder, PAPER["questions"], k=4)
    assert report.hit_rate >= 0.9
    assert report.mrr >= 0.6
    assert report.pass_rate == 1.0


def test_off_topic_question_scores_below_calibrated_threshold(sample_store, embedder):
    best = sample_store.search(embedder.embed_query("Who is the CEO of Apple?"), k=1)[0]
    assert best.score < sample_store.min_score
