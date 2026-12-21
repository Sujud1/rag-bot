"""Step 1: turn PDF files into clean text, one record per page.

Each page keeps its page number and source file so that answers can cite
exactly where their information came from.
"""

from __future__ import annotations

import re
import sys
import unicodedata
import warnings
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class Page:
    """The text of one PDF page plus where it came from."""

    text: str
    page_num: int  # 1-based, like the number printed on the page
    source: str  # file name, e.g. "sample.pdf"


def clean_text(text: str) -> str:
    """Normalize raw extracted text so that search matches reliably.

    - NFKC folds look-alike characters into plain ones (math italic 'n' -> 'n',
      the 'fi' ligature -> 'f' + 'i'), so a typed question can match them.
    - Runs of spaces/tabs become one space; trailing spaces are removed.
    - Three or more newlines collapse to a blank line.
    We keep single newlines: they are harmless for embeddings and they keep
    some structure (headings, list items) for a human reading the source.
    """
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(path: str | Path) -> list[Page]:
    """Extract and clean the text of every page in one PDF.

    Pages with no extractable text (blank or scanned images) are skipped.
    If the whole file has no text, we warn: it probably needs OCR.
    """
    path = Path(path)
    reader = PdfReader(path)
    pages: list[Page] = []
    for i, pdf_page in enumerate(reader.pages, start=1):
        text = clean_text(pdf_page.extract_text() or "")
        if text:
            pages.append(Page(text=text, page_num=i, source=path.name))

    if not pages:
        warnings.warn(
            f"No text found in {path.name}. It may be a scanned PDF (needs OCR).",
            stacklevel=2,
        )
    return pages


def load_pdfs(paths: list[str | Path]) -> list[Page]:
    """Load several PDFs into one flat list of pages."""
    pages: list[Page] = []
    for path in paths:
        pages.extend(load_pdf(path))
    return pages


if __name__ == "__main__":
    # Demo:  python -m rag.pdf_loader data/sample.pdf
    # Windows consoles often use a legacy code page (e.g. cp1255) that cannot
    # print math symbols, so we switch stdout to UTF-8 for this demo.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    for page in load_pdfs(sys.argv[1:] or ["data/sample.pdf"]):
        print(f"=== {page.source} | page {page.page_num} | {len(page.text)} chars ===")
        print(page.text[:300])
        print()
