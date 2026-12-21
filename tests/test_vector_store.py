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


# ---------- multi-query search (Reciprocal Rank Fusion) ----------

def test_search_many_with_one_query_matches_search():
    store, vectors = make_store()
    q = vectors[5]
    assert [r.chunk.chunk_id for r in store.search_many(q[None, :], k=5)] == \
           [r.chunk.chunk_id for r in store.search(q, k=5)]


def test_search_many_keeps_each_querys_best_match():
    # Two very different queries: each one's exact match must survive fusion,
    # even though both are compared on different "scales".
    store, vectors = make_store()
    results = store.search_many(np.stack([vectors[2], vectors[11]]), k=2)
    assert {r.chunk.chunk_id for r in results} == {2, 11}


def test_search_many_reports_best_cosine_score():
    # Ranking is by fused rank, but each result's score is its best raw
    # cosine similarity over the queries (so the relevance threshold works).
    store, vectors = make_store()
    query_vectors = np.stack([vectors[4], unit(np.ones(DIM))])
    for r in store.search_many(query_vectors, k=len(store)):
        expected = (store.vectors[r.chunk.chunk_id] @ query_vectors.T).max()
        assert r.score == pytest.approx(float(expected), abs=1e-6)


def test_search_many_is_round_robin_over_queries():
    # Query A ranks a1 > a2 > ...; query B ranks b1 > b2 > ... (disjoint).
    # Result must alternate a1, b1, a2, b2 - neither query can crowd out the
    # other, whatever their score scales.
    store = VectorStore(2)
    vecs = unit(np.array([[1, 0.01], [1, 0.2], [0.01, 1], [0.2, 1]], dtype=np.float32))
    store.add([Chunk(t, "d.pdf", 1, i) for i, t in enumerate(["a1", "a2", "b1", "b2"])], vecs)
    queries = unit(np.array([[1, 0], [0, 1]], dtype=np.float32))
    assert [r.chunk.text for r in store.search_many(queries, k=4)] == ["a1", "b1", "a2", "b2"]


def test_search_many_skips_duplicates():
    store, vectors = make_store()
    results = store.search_many(np.stack([vectors[3], vectors[3]]), k=3)
    ids = [r.chunk.chunk_id for r in results]
    assert len(ids) == len(set(ids)) == 3 and ids[0] == 3


def test_search_many_edge_cases():
    store, _ = make_store()
    assert store.search_many(np.empty((0, DIM)), k=3) == []
    assert VectorStore(DIM).search_many(unit(np.ones((1, DIM))), k=3) == []
