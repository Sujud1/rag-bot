"""The INGEST half of RAG: PDFs -> pages -> chunks -> vectors -> VectorStore."""

from __future__ import annotations

from pathlib import Path

from rag.calibration import calibrate_threshold
from rag.chunker import chunk_pages
from rag.embedder import Embedder
from rag.pdf_loader import load_pdfs
from rag.references import drop_reference_chunks
from rag.vector_store import VectorStore


def build_index(
    pdf_paths: list[str | Path],
    embedder: Embedder,
    chunk_size: int = 650,
    overlap: int = 120,
    skip_references: bool = True,
) -> VectorStore:
    pages = load_pdfs(pdf_paths)
    chunks = chunk_pages(pages, chunk_size, overlap)
    dropped = []
    if skip_references:
        # Bibliographies match every topic word and answer nothing.
        chunks, dropped = drop_reference_chunks(chunks)
    store = VectorStore(embedder.dim, model_name=embedder.model_name)
    store.add(chunks, embedder.embed([c.text for c in chunks]))
    store.skipped_references = len(dropped)
    # Measure this index's own relevance threshold from real scores.
    store.min_score = calibrate_threshold(store.vectors, embedder)
    return store
