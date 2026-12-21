"""Step 3: turn text into vectors (embeddings) that capture meaning.

Texts with similar meaning get vectors pointing in similar directions, even
when they share no words ("PIE" vs "inclusion-exclusion principle").
We L2-normalize every vector to length 1, so later the dot product of two
vectors IS their cosine similarity - one fast matrix multiply in Step 4.
"""

from __future__ import annotations

import os
import sys

import numpy as np

# Small, fast, runs on CPU, 384-dimensional output, free and offline.
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Retrieval-trained models are "asymmetric": a short question and the long
# passage that answers it are encoded differently, signalled by a prefix.
# Using the wrong prefix (or none) silently degrades search quality.
# model name -> (query prefix, passage prefix)
PREFIXES: dict[str, tuple[str, str]] = {
    "BAAI/bge-small-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
}

# Silence a harmless Hugging Face cache warning on Windows.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class Embedder:
    """Wraps a sentence-transformers model behind a tiny interface."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        # Imported here (not at the top) because importing torch takes a few
        # seconds; code that never embeds shouldn't pay for it.
        import huggingface_hub
        import transformers
        from sentence_transformers import SentenceTransformer

        # Keep the terminal clean: hide model-loading progress bars and
        # informational warnings from the Hugging Face libraries.
        transformers.logging.set_verbosity_error()
        transformers.logging.disable_progress_bar()
        huggingface_hub.utils.logging.set_verbosity_error()

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dim: int = self.model.get_embedding_dimension()
        # Tokens beyond this are silently ignored by the model!
        self.max_tokens: int = self.model.max_seq_length
        self.query_prefix, self.passage_prefix = PREFIXES.get(model_name, ("", ""))

    def _encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embed document passages -> float32 array (len(texts), dim).

        Each row has length 1 (normalize_embeddings=True).
        """
        return self._encode([self.passage_prefix + t for t in texts], batch_size)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        """Embed several questions (with the model's query prefix, if any)."""
        return self._encode([self.query_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        """Embed one question -> vector of shape (dim,)."""
        return self.embed_queries([text])[0]

    def count_tokens(self, text: str) -> int:
        """How many tokens the model sees for a passage (incl. prefix and special tokens)."""
        return len(self.model.tokenizer(self.passage_prefix + text)["input_ids"])


if __name__ == "__main__":
    # Demo:  python -m rag.embedder
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from rag.chunker import chunk_pages
    from rag.pdf_loader import load_pdf

    emb = Embedder()
    sentences = [
        "The inclusion-exclusion principle counts the size of a union of sets.",
        "PIE is a counting technique for overlapping sets.",
        "A derangement is a permutation with no fixed points.",
        "The weather in Tel Aviv is sunny today.",
    ]
    vecs = emb.embed(sentences)
    print(f"model: {emb.model_name}  dim: {emb.dim}  max tokens: {emb.max_tokens}")
    print(f"vector norms (should all be 1.0): {np.linalg.norm(vecs, axis=1).round(3)}")
    print("\ncosine similarity matrix (dot products of unit vectors):")
    sims = vecs @ vecs.T
    for i, s in enumerate(sentences):
        row = "  ".join(f"{x:5.2f}" for x in sims[i])
        print(f"  [{i}] {row}   {s[:45]}")

    # Are our chunks short enough for the model? (Step 2's 800-char default)
    chunks = chunk_pages(load_pdf("data/sample.pdf"))
    tokens = [emb.count_tokens(c.text) for c in chunks]
    over = sum(t > emb.max_tokens for t in tokens)
    print(f"\nchunk tokens: min {min(tokens)}, avg {sum(tokens) // len(tokens)}, "
          f"max {max(tokens)}; {over}/{len(chunks)} chunks exceed {emb.max_tokens}")
