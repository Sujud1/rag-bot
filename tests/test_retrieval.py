"""Regression test for retrieval quality on the sample PDF.

If a change to cleaning, chunking or embedding makes search worse, this
fails - before anyone notices bad answers from the chatbot.
"""

import pytest

from rag.retrieval_eval import evaluate, load_questions


@pytest.fixture
def setup(sample_store, embedder):  # shared fixtures from conftest.py
    return sample_store, embedder


def test_retrieval_quality_on_sample(setup):
    store, embedder = setup
    report = evaluate(store, embedder, load_questions(), k=4)
    assert report.hit_rate >= 0.9
    assert report.mrr >= 0.8


def test_off_topic_question_scores_low(setup):
    store, embedder = setup
    best = store.search(embedder.embed_query("What is the capital of France?"), k=1)[0]
    on_topic = store.search(embedder.embed_query("What are the Bonferroni inequalities?"), k=1)[0]
    assert best.score < 0.3 < on_topic.score
