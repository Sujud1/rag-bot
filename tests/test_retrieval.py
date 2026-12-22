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


def test_metrics_are_computed_exactly():
    """hit@1, hit@k and MRR on a toy index where we know every rank."""
    import numpy as np

    from rag.chunker import Chunk
    from rag.vector_store import VectorStore

    class OneHotEmbedder:  # question i -> unit vector i
        def embed_queries(self, texts):
            return np.stack([np.eye(3, dtype=np.float32)[int(t[-1])] for t in texts])

    store = VectorStore(dim=3)
    store.add([Chunk(f"c{i}", "d.pdf", page_num=i + 1, chunk_id=i) for i in range(3)],
              np.eye(3, dtype=np.float32))
    questions = [
        {"question": "q0", "pages": [1]},  # best chunk is page 1 -> rank 1
        {"question": "q1", "pages": [1]},  # best chunk is page 2; page 1 comes later
        {"question": "q2", "pages": [9]},  # no chunk on page 9 -> miss
    ]
    report = evaluate(store, OneHotEmbedder(), questions, k=3, keyword_weight=0)
    ranks = [r.rank for r in report.rows]
    assert ranks[0] == 1 and ranks[1] in (2, 3) and ranks[2] is None
    assert report.hit1 == pytest.approx(1 / 3)
    assert report.hit_rate == pytest.approx(2 / 3)
    assert report.mrr == pytest.approx((1 + 1 / ranks[1]) / 3)
