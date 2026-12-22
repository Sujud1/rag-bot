"""Step 4: a tiny vector database - store chunk vectors, find the nearest ones.

Because every vector has length 1 (Step 3), cosine similarity is just a dot
product, and scoring the query against ALL n chunks is one matrix-vector
multiply: (n, d) @ (d,) -> (n,). That's O(n*d) - instant for thousands of
chunks. Real vector DBs (FAISS, HNSW indexes) use approximate nearest-
neighbour search to stay fast at millions of vectors; the idea is the same.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from rag.bm25 import BM25
from rag.chunker import Chunk

# Weight of the keyword (BM25) score next to the cosine similarity. BM25 is
# scaled to 0-1 per query first. Measured on both evals: 0.1-0.15 is best;
# from 0.2 up, keyword matches start pushing correct chunks out of the top 4.
KEYWORD_WEIGHT = 0.15

VECTORS_FILE = "vectors.npy"
CHUNKS_FILE = "chunks.json"


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity in [-1, 1]; higher = more similar


class VectorStore:
    def __init__(self, dim: int, model_name: str = ""):
        self.dim = dim
        # Which embedding model made these vectors. A query MUST be embedded
        # with the same model, or the similarity scores are meaningless.
        self.model_name = model_name
        self.vectors = np.empty((0, dim), dtype=np.float32)
        self.chunks: list[Chunk] = []
        # Relevance threshold calibrated for this index (see calibration.py).
        self.min_score: float | None = None
        self._bm25: BM25 | None = None  # keyword index, built on first use
        self.skipped_references = 0  # bibliography chunks left out at ingest

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Append chunks and their vectors (row i belongs to chunks[i])."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected vectors of shape (n, {self.dim}), got {vectors.shape}")
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self.vectors = np.vstack([self.vectors, vectors])
        self.chunks.extend(chunks)
        self._bm25 = None  # rebuilt lazily for the new chunks

    def search(self, query_vector: np.ndarray, k: int = 4) -> list[SearchResult]:
        """Return the k chunks most similar to the query, best first."""
        if len(self) == 0 or k <= 0:
            return []
        query_vector = np.asarray(query_vector, dtype=np.float32)
        if query_vector.shape != (self.dim,):
            raise ValueError(f"expected query of shape ({self.dim},), got {query_vector.shape}")

        scores = self.vectors @ query_vector  # one dot product per chunk
        k = min(k, len(self))
        # argpartition finds the top k in O(n) without sorting everything;
        # then we sort just those k. (Full argsort would be O(n log n).)
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [SearchResult(self.chunks[i], float(scores[i])) for i in top]

    def keyword_scores(self, query: str) -> np.ndarray:
        """BM25 score of every chunk for this query, scaled so the best is 1."""
        if self._bm25 is None:
            self._bm25 = BM25([c.text for c in self.chunks])
        scores = self._bm25.scores(query)
        top = scores.max() if len(scores) else 0.0
        return scores / top if top > 0 else scores

    def search_many(
        self,
        query_vectors: np.ndarray,
        k: int = 4,
        query_texts: list[str] | None = None,
        keyword_weight: float = KEYWORD_WEIGHT,
    ) -> list[SearchResult]:
        """Multi-query HYBRID search, merged round-robin.

        Hybrid: if query_texts are given (one per vector), each query gets
        TWO rankings in the round-robin: cosine + keyword_weight * BM25 (so
        exact words - names, numbers, rare terms - count), and plain cosine.
        Keeping the plain ranking guarantees the best semantic match is never
        pushed out by keyword hits: with hybrid ranking alone, the vague "What
        method does the paper propose?" lost its best passage to chunks that
        merely contain "method" and "paper" (measured: MRR 0.80 vs 0.82).

        Used with [rewritten question, original question]: take query 1's
        best chunk, then query 2's best, then query 1's 2nd best, ... skipping
        duplicates, until we have k. Every phrasing is guaranteed its top
        matches, which is what we want when ONE of them may be poor:
        - merging by max score fails because a rewrite stuffed with topic words
          scores ~0.7 on generic chunks and drowns out a precise 0.45 match;
        - Reciprocal Rank Fusion fails the other way: it rewards agreement, so
          a chunk ranked 1st by a good rewrite but 50th by a vague original
          loses to mediocre chunks both rank ~5th. (Both measured on our evals.)
        The returned score is the chunk's best COSINE similarity (not the
        hybrid score), so the calibrated relevance threshold keeps its meaning.
        """
        query_vectors = np.atleast_2d(np.asarray(query_vectors, dtype=np.float32))
        if len(self) == 0 or k <= 0 or query_vectors.shape[0] == 0:
            return []
        scores = self.vectors @ query_vectors.T  # (n_chunks, n_queries)
        hybrid = query_texts is not None and keyword_weight > 0
        if hybrid and len(query_texts) != scores.shape[1]:
            raise ValueError(f"{len(query_texts)} query texts for {scores.shape[1]} vectors")
        rankings = []  # each: chunk indices, best first
        for j, col in enumerate(scores.T):
            if hybrid:
                mixed = col + keyword_weight * self.keyword_scores(query_texts[j])
                rankings.append(np.argsort(-mixed))
            rankings.append(np.argsort(-col))
        best = scores.max(axis=1)
        picked: list[int] = []
        k = min(k, len(self))
        for depth in range(len(self)):
            for ranking in rankings:
                i = int(ranking[depth])
                if i not in picked:
                    picked.append(i)
                if len(picked) == k:
                    return [SearchResult(self.chunks[j], float(best[j])) for j in picked]
        return [SearchResult(self.chunks[j], float(best[j])) for j in picked]

    def save(self, directory: str | Path) -> None:
        """Save as two plain files: vectors.npy (numbers) + chunks.json (text)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / VECTORS_FILE, self.vectors)
        meta = {
            "dim": self.dim,
            "model_name": self.model_name,
            "min_score": self.min_score,
            "chunks": [asdict(c) for c in self.chunks],
        }
        (directory / CHUNKS_FILE).write_text(
            json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> VectorStore:
        directory = Path(directory)
        meta = json.loads((directory / CHUNKS_FILE).read_text(encoding="utf-8"))
        store = cls(dim=meta["dim"], model_name=meta["model_name"])
        store.add(
            [Chunk(**c) for c in meta["chunks"]],
            np.load(directory / VECTORS_FILE),
        )
        store.min_score = meta.get("min_score")  # absent in older indexes
        return store

    def doc_names(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    @staticmethod
    def exists(directory: str | Path) -> bool:
        directory = Path(directory)
        return (directory / VECTORS_FILE).exists() and (directory / CHUNKS_FILE).exists()
