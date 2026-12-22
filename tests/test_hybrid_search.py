"""BM25, hybrid search and reference skipping."""

import math

import numpy as np
import pytest

from rag.bm25 import BM25, tokenize
from rag.chunker import Chunk
from rag.references import citation_signals, drop_reference_chunks
from rag.vector_store import VectorStore


def chunk(text, i=0, source="doc.pdf", page=1):
    return Chunk(text=text, source=source, page_num=page, chunk_id=i)


# ---------- BM25 ----------
def test_tokenize_lowercases_drops_stopwords_and_folds_plurals():
    assert tokenize("The Students' results ARE in the studies") == ["student", "result", "study"]
    assert tokenize("class 9 of 1,000") == tokenize("class 9 of 1000") == ["class", "9", "1000"]


def test_bm25_matches_hand_computed_score():
    bm = BM25(["apple banana", "banana cherry", "cherry date"], k1=1.5, b=0.75)
    idf_apple = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    # doc 0 has length 2 = average length, so the length factor is 1.
    expected = idf_apple * 1 * 2.5 / (1 + 1.5)
    assert bm.scores("apple")[0] == pytest.approx(expected, rel=1e-5)
    assert list(bm.scores("apple")[1:]) == [0, 0]


def test_bm25_rewards_rare_words_more():
    bm = BM25(["common rare", "common", "common", "common"])
    assert bm.idf["rare"] > bm.idf["common"]


def test_bm25_unknown_words_and_empty_index():
    assert BM25(["a b c"]).scores("zebra").tolist() == [0.0]
    assert BM25([]).scores("anything").tolist() == []


# ---------- hybrid search ----------
def make_store(texts, vectors):
    store = VectorStore(dim=vectors.shape[1])
    store.add([chunk(t, i) for i, t in enumerate(texts)], vectors)
    return store


def test_keyword_scores_are_scaled_to_one():
    store = make_store(["gpt tutor guardrails", "learning outcomes"], np.eye(2, dtype=np.float32))
    assert store.keyword_scores("guardrails").tolist() == [1.0, 0.0]


def test_hybrid_lifts_exact_keyword_match_but_keeps_best_semantic_match():
    texts = ["semantic neighbour", "mentions Bonferroni inequalities", "unrelated", "also unrelated"]
    vectors = np.eye(4, dtype=np.float32)
    query = np.array([0.6, 0.5, 0.0, 0.0], dtype=np.float32)  # cosine: 0.6 vs 0.5
    store = make_store(texts, vectors)

    dense = store.search_many(query[None, :], k=1)
    assert dense[0].chunk.text == "semantic neighbour"

    hybrid = store.search_many(query[None, :], k=2, query_texts=["Bonferroni"], keyword_weight=0.15)
    # The keyword match comes first, and the best cosine match is still kept.
    assert [r.chunk.text for r in hybrid] == ["mentions Bonferroni inequalities", "semantic neighbour"]
    # Scores stay plain cosine similarities, so the relevance threshold still applies.
    assert [round(r.score, 2) for r in hybrid] == [0.5, 0.6]


def test_keyword_weight_zero_is_plain_vector_search():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(6, 3)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    store = make_store([f"text {i}" for i in range(6)], vectors)
    q = vectors[2]
    assert store.search_many(q[None, :], k=6, query_texts=["text 4"], keyword_weight=0) == \
        store.search_many(q[None, :], k=6)


def test_query_texts_must_match_vectors():
    store = make_store(["a", "b"], np.eye(2, dtype=np.float32))
    with pytest.raises(ValueError, match="query texts"):
        store.search_many(np.eye(2, dtype=np.float32), k=1, query_texts=["only one"])


def test_keyword_index_is_rebuilt_after_add():
    store = make_store(["alpha"], np.eye(2, dtype=np.float32)[:1])
    assert store.keyword_scores("beta").tolist() == [0.0]
    store.add([chunk("beta", 1)], np.eye(2, dtype=np.float32)[1:])
    assert store.keyword_scores("beta").tolist() == [0.0, 1.0]


# ---------- reference skipping ----------
BIB_1 = (
    "12. J. Maynez, S. Narayan, On faithfulness and factuality (2020).\n"
    "13. A. Extance, ChatGPT has entered the classroom. Nature 623, 474-477 (2023).\n"
    "14. S. Ruan et al., Supporting math learning (2019). doi:10.1145/1"
)
BIB_2 = (
    "Stanley, Richard P. (1986), Enumerative Combinatorics, ISBN 0-534-06546-5\n"
    "van Lint, J.H.; Wilson (1992), A Course in Combinatorics, pp. 77-8\n"
    "Graham, R.L. et al. (1995), Handbook of Combinatorics, ISBN 978-0-262"
)
HISTORY = (
    "The principle is attributed to Abraham de Moivre (1718), Daniel da Silva (1854) "
    "and J. J. Sylvester (1883)."
)


def test_citation_signals_separate_bibliography_from_text():
    assert citation_signals(BIB_1) >= 4 and citation_signals(BIB_2) >= 4
    assert citation_signals(HISTORY) <= 3
    assert citation_signals("Students who used GPT Base did 17% worse on the exam.") == 0


def test_drops_reference_blocks_but_keeps_the_boundary_chunk():
    chunks = [chunk("intro text", 0), chunk(HISTORY, 1), chunk("results", 2),
              chunk(BIB_1, 3), chunk(BIB_2, 4), chunk(BIB_1, 5)]
    kept, dropped = drop_reference_chunks(chunks)
    # Chunk 3 starts the block; it may still hold the end of the real text.
    assert [c.chunk_id for c in kept] == [0, 1, 2, 3]
    assert [c.chunk_id for c in dropped] == [4, 5]


def test_a_single_citation_heavy_chunk_is_kept():
    chunks = [chunk("intro", 0), chunk(BIB_1, 1), chunk("more text", 2)]
    assert drop_reference_chunks(chunks)[1] == []


def test_neighbours_from_another_document_dont_count():
    chunks = [chunk(BIB_1, 0, source="a.pdf"), chunk(BIB_2, 1, source="b.pdf")]
    assert drop_reference_chunks(chunks)[1] == []


def test_ingest_skips_the_sample_bibliography(sample_store):
    assert sample_store.skipped_references > 0
    assert all("ISBN" not in c.text for c in sample_store.chunks)
