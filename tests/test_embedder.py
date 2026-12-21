"""These tests load the real (small, local) embedding model once per run."""

import numpy as np
import pytest

from rag.embedder import Embedder


@pytest.fixture(scope="module")
def emb():
    return Embedder()


def test_shape_dtype_and_unit_length(emb):
    vecs = emb.embed(["hello", "world", "sets and unions"])
    assert vecs.shape == (3, emb.dim)
    assert vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)


def test_empty_input(emb):
    assert emb.embed([]).shape == (0, emb.dim)


def test_query_is_one_vector(emb):
    assert emb.embed_query("what is PIE?").shape == (emb.dim,)


def test_similar_meaning_scores_higher_than_unrelated(emb):
    a, b, c = emb.embed([
        "How many elements are in the union of two sets?",
        "The size of A union B equals |A| + |B| - |A intersect B|.",
        "My favourite pizza topping is mushrooms.",
    ])
    assert a @ b > a @ c


def test_default_chunks_fit_model_limit(emb):
    # Guards the Step 2 default chunk size: every chunk of the (math-heavy)
    # sample must fit in the model's token window, or its end is ignored.
    # 800 chars failed this (5/56 chunks > 256 tokens); 650 passes.
    from rag.chunker import chunk_pages
    from rag.pdf_loader import load_pdf

    chunks = chunk_pages(load_pdf("data/sample.pdf"))
    assert max(emb.count_tokens(c.text) for c in chunks) <= emb.max_tokens
