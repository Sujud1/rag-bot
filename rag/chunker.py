"""Step 2: split page text into small, overlapping chunks for retrieval.

Small chunks give focused embeddings (one topic per vector); overlap makes
sure a fact that straddles a cut still appears whole in at least one chunk.
Chunks never cross page boundaries, so every chunk has one exact page number.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass

from rag.pdf_loader import Page, load_pdf

# Preferred cut points, best first. Sentence ends beat "\n" because in PDF
# text a single newline is usually just a visual line wrap.
SEPARATORS = ("\n\n", ".\n", ". ", "\n", " ")
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Chunk:
    """A piece of a page: the unit we embed, search and cite."""

    text: str
    source: str
    page_num: int
    chunk_id: int  # position in the full list of chunks


def _find_break(text: str, start: int, end: int, min_len: int) -> int:
    """Return the best cut position in text[start:end], searching backward.

    Only boundaries at least `min_len` chars after `start` are accepted, so
    we never cut a tiny chunk just because a separator appeared early.
    Falls back to a hard cut at `end` (e.g. one very long "word").
    """
    for sep in SEPARATORS:
        idx = text.rfind(sep, start + min_len, end)
        if idx != -1:
            return idx + len(sep)  # cut *after* the separator
    return end


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into chunks of at most `chunk_size` chars, `overlap` shared.

    Sliding window: take up to chunk_size chars, move the cut back to a
    natural boundary, then start the next window `overlap` chars before
    the cut (aligned to the start of a word).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = text.strip()
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            end = _find_break(text, start, end, min_len=chunk_size // 2)

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break

        # Step back by `overlap`, but ALWAYS move forward at least 1 char,
        # otherwise a large overlap could loop forever on the same window.
        next_start = max(end - overlap, start + 1)
        # Don't start mid-word: if we landed inside a word, jump past the
        # next run of whitespace (spaces OR newlines), if there is one.
        if not text[next_start - 1].isspace():
            ws = _WHITESPACE.search(text, next_start, end)
            if ws:
                next_start = ws.end()
        start = next_start
    return chunks


def chunk_pages(
    pages: list[Page], chunk_size: int = 800, overlap: int = 150
) -> list[Chunk]:
    """Chunk every page, keeping each chunk's source file and page number."""
    chunks: list[Chunk] = []
    for page in pages:
        for piece in chunk_text(page.text, chunk_size, overlap):
            chunks.append(
                Chunk(
                    text=piece,
                    source=page.source,
                    page_num=page.page_num,
                    chunk_id=len(chunks),
                )
            )
    return chunks


if __name__ == "__main__":
    # Demo:  python -m rag.chunker data/sample.pdf
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample.pdf"
    pages = load_pdf(path)
    chunks = chunk_pages(pages)
    sizes = [len(c.text) for c in chunks]
    print(f"{len(pages)} pages -> {len(chunks)} chunks")
    print(f"chunk size: min {min(sizes)}, avg {sum(sizes) // len(sizes)}, max {max(sizes)}")

    # Show two neighbouring chunks so the overlap is visible.
    a, b = chunks[0], chunks[1]
    print(f"\n--- chunk {a.chunk_id} (page {a.page_num}), last 200 chars ---")
    print("..." + a.text[-200:])
    print(f"\n--- chunk {b.chunk_id} (page {b.page_num}), first 200 chars ---")
    print(b.text[:200] + "...")
