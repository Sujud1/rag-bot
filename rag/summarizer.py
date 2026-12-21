"""Whole-document summaries with map-reduce.

"Summarize the paper" can't be answered by retrieving 4 chunks: the answer
depends on ALL of them. So:

  map:    split the chunks into groups (in reading order, one document at a
          time) and summarize each group, citing pages like [p. 3].
  reduce: combine the partial summaries into one overview.

This scales to long documents (each call sees one group, not the whole
file), and every claim still points back to a page.
"""

from __future__ import annotations

from rag.chunker import Chunk
from rag.llm import LLMProvider

GROUP_CHARS = 12_000  # ~3k tokens of text per map call

MAP_SYSTEM = """You summarize one part of a document for a later overall summary.
Use ONLY the given text. Keep concrete facts: goals, methods, data, numbers, findings, conclusions.
After each point, cite the page it came from, like [p. 3] (with several documents: [file.pdf p. 3]).
Write in English, as concise bullet points."""

REDUCE_SYSTEM = """You write the final summary of the user's document(s) from partial summaries of consecutive parts.
Use ONLY information in the partial summaries; do not add outside knowledge.
Keep the page citations exactly as given, like [p. 3], after each claim.
Structure: one short paragraph saying what the document is and its main point, then the key points
(e.g. question/goal, method, main results, conclusions or limitations) as bullets. Be concise."""


def group_chunks(chunks: list[Chunk], max_chars: int = GROUP_CHARS) -> list[list[Chunk]]:
    """Consecutive groups of chunks, each under max_chars, never mixing documents."""
    groups: list[list[Chunk]] = []
    current: list[Chunk] = []
    size = 0
    for c in sorted(chunks, key=lambda c: c.chunk_id):
        new_doc = bool(current) and c.source != current[-1].source
        if current and (new_doc or size + len(c.text) > max_chars):
            groups.append(current)
            current, size = [], 0
        current.append(c)
        size += len(c.text)
    if current:
        groups.append(current)
    return groups


def _format_group(group: list[Chunk], several_docs: bool) -> str:
    parts = []
    for c in group:
        label = f"[{c.source} p. {c.page_num}]" if several_docs else f"[p. {c.page_num}]"
        parts.append(f"{label}\n{c.text}")
    return "\n\n".join(parts)


def summarize_groups(llm: LLMProvider, chunks: list[Chunk]) -> list[str]:
    """The map step. Results are language-independent, so they can be cached."""
    several_docs = len({c.source for c in chunks}) > 1
    groups = group_chunks(chunks)
    partials = []
    for i, group in enumerate(groups, start=1):
        text = _format_group(group, several_docs)
        partials.append(llm.generate(MAP_SYSTEM, f"Part {i} of {len(groups)}:\n\n{text}"))
    return partials


def combine_summaries(
    llm: LLMProvider, partials: list[str], doc_names: list[str], language: str, request: str
) -> str:
    """The reduce step, written in the user's language."""
    joined = "\n\n".join(f"Part {i}:\n{p}" for i, p in enumerate(partials, start=1))
    prompt = (
        f"Documents: {', '.join(doc_names)}\n"
        f"The user asked: {request}\n"
        f"Write the summary in {language}.\n\n"
        f"Partial summaries, in reading order:\n\n{joined}"
    )
    return llm.generate(REDUCE_SYSTEM, prompt)
