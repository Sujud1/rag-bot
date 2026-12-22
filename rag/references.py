"""Drop bibliography chunks at ingest time.

A paper's reference list repeats its title and topic words ("generative AI",
"learning", "mathematics"), so its chunks look relevant to almost any
question and steal top-k slots from the passages that actually answer it.
They never answer a question about the paper themselves.

(Only the BLOCK is dropped; the first chunk of the block is kept, since it
usually still contains the end of the real text.)

How we recognise them: count "citation signals" - years in brackets like
(2023), "et al.", ISBN, doi, arXiv, "pp. 51", and numbered entries like
"12. J. Maynez". Measured on our two documents, normal text has 0-3 signals
per chunk and bibliography chunks have 4-19. Because a bibliography is a
BLOCK, a chunk is only dropped if a neighbouring chunk of the same document
is flagged too - so a single history paragraph full of dates survives.
"""

from __future__ import annotations

import re

from rag.chunker import Chunk

MIN_SIGNALS = 4  # normal text measured 0-3; bibliographies 4-19

_SIGNAL = re.compile(
    r"\((?:19|20)\d\d[a-z]?\)"           # (2023)
    r"|\b(?:19|20)\d\d[a-z]?\)"          # ..., 2009)
    r"|\b(?:19|20)\d\d, p[pg]?\."        # 1992, pg.
    r"|et al\."
    r"|\bISBN\b|\bdoi\b|arXiv"
    r"|\bp[pg]\. \d"                     # pp. 51
    r"|(?:^|\n)\d{1,3}\. +(?:[A-Z]\.|[a-z]+ [A-Z])",  # "12. J. Maynez", "3. van Lint"
    re.IGNORECASE,
)


def citation_signals(text: str) -> int:
    return len(_SIGNAL.findall(text))


def drop_reference_chunks(chunks: list[Chunk]) -> tuple[list[Chunk], list[Chunk]]:
    """Split chunks into (kept, dropped). Order is preserved."""
    flagged = [citation_signals(c.text) >= MIN_SIGNALS for c in chunks]

    # Drop a flagged chunk only if the chunk BEFORE it (same document) is
    # flagged too. So the first chunk of a block is kept: it usually mixes the
    # end of the real text (a proof, a See-also list) with the first entries.
    drop = [
        flagged[i] and i > 0 and flagged[i - 1] and chunks[i - 1].source == chunks[i].source
        for i in range(len(chunks))
    ]
    kept = [c for c, d in zip(chunks, drop) if not d]
    dropped = [c for c, d in zip(chunks, drop) if d]
    return kept, dropped
