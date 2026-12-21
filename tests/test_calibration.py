import numpy as np

from rag.calibration import (
    MARGIN,
    MAX_THRESHOLD,
    MIN_THRESHOLD,
    calibrate_threshold,
    off_topic_scores,
)
from rag.vector_store import VectorStore


def test_threshold_beats_every_off_topic_question(sample_store, embedder):
    floor = off_topic_scores(sample_store.vectors, embedder).max()
    assert sample_store.min_score >= floor + MARGIN - 1e-3


def test_real_questions_beat_the_threshold(sample_store, embedder):
    q = embedder.embed_query("What are the Bonferroni inequalities?")
    assert sample_store.search(q, k=1)[0].score > sample_store.min_score


def test_threshold_is_clamped(embedder):
    # A "document" made of the off-topic questions themselves: its noise
    # floor is ~1.0, so the guard rail must cap the threshold.
    from rag.calibration import OFF_TOPIC_QUESTIONS

    vectors = embedder.embed(list(OFF_TOPIC_QUESTIONS))
    assert calibrate_threshold(vectors, embedder) == MAX_THRESHOLD
    assert calibrate_threshold(np.zeros((1, embedder.dim), np.float32), embedder) == MIN_THRESHOLD


def test_threshold_survives_save_and_load(sample_store, tmp_path):
    sample_store.save(tmp_path)
    assert VectorStore.load(tmp_path).min_score == sample_store.min_score
