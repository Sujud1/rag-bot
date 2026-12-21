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

from rag.chunker import Chunk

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

    def save(self, directory: str | Path) -> None:
        """Save as two plain files: vectors.npy (numbers) + chunks.json (text)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / VECTORS_FILE, self.vectors)
        meta = {
            "dim": self.dim,
            "model_name": self.model_name,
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
        return store

    @staticmethod
    def exists(directory: str | Path) -> bool:
        directory = Path(directory)
        return (directory / VECTORS_FILE).exists() and (directory / CHUNKS_FILE).exists()
