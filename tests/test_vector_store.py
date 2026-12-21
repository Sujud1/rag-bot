"""Vector store tests use random unit vectors - no embedding model needed."""

import numpy as np
import pytest

from rag.chunker import Chunk
from rag.vector_store import VectorStore

DIM = 8


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def make_store(n=20, seed=0):
    rng = np.random.default_rng(seed)
    vectors = unit(rng.normal(size=(n, DIM)))
    chunks = [Chunk(f"chunk {i}", "doc.pdf", i // 5 + 1, i) for i in range(n)]
    store = VectorStore(DIM, model_name="fake-model")
    store.add(chunks, vectors)
    return store, vectors


def test_exact_match_ranks_first_with_score_one():
    store, vectors = make_store()
    results = store.search(vectors[7], k=3)
    assert results[0].chunk.chunk_id == 7
    assert results[0].score == pytest.approx(1.0, abs=1e-5)


def test_results_sorted_and_match_brute_force():
    store, vectors = make_store()
    query = unit(np.arange(DIM, dtype=np.float32))
    results = store.search(query, k=5)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    expected = np.argsort(-(vectors @ query))[:5]  # slow but obviously right
    assert [r.chunk.chunk_id for r in results] == list(expected)


def test_k_larger_than_store_returns_everything():
    store, vectors = make_store(n=3)
    assert len(store.search(vectors[0], k=10)) == 3


def test_empty_store_and_zero_k():
    store = VectorStore(DIM)
    assert store.search(unit(np.ones(DIM)), k=4) == []
    full, vectors = make_store()
    assert full.search(vectors[0], k=0) == []


def test_wrong_dimensions_are_rejected():
    store, _ = make_store()
    with pytest.raises(ValueError):
        store.search(np.ones(DIM + 1, dtype=np.float32))
    with pytest.raises(ValueError):
        store.add([Chunk("x", "d.pdf", 1, 0)], np.ones((1, DIM + 1)))
    with pytest.raises(ValueError):
        store.add([Chunk("x", "d.pdf", 1, 0)], np.ones((2, DIM)))


def test_add_accumulates():
    store, _ = make_store(n=4)
    store.add([Chunk("more", "e.pdf", 1, 4)], unit(np.ones((1, DIM))))
    assert len(store) == 5 and store.vectors.shape == (5, DIM)


def test_save_load_round_trip(tmp_path):
    store, vectors = make_store()
    store.save(tmp_path / "index")
    assert VectorStore.exists(tmp_path / "index")

    loaded = VectorStore.load(tmp_path / "index")
    assert loaded.model_name == "fake-model"
    assert loaded.chunks == store.chunks
    np.testing.assert_array_equal(loaded.vectors, store.vectors)
    assert loaded.search(vectors[3], k=1)[0].chunk.chunk_id == 3


def test_unicode_text_survives_save(tmp_path):
    store = VectorStore(DIM)
    store.add([Chunk("|A ∪ B| = |A| + |B| − |A ∩ B|", "d.pdf", 1, 0)], unit(np.ones((1, DIM))))
    store.save(tmp_path)
    assert VectorStore.load(tmp_path).chunks[0].text == "|A ∪ B| = |A| + |B| − |A ∩ B|"
