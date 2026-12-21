import pytest

from rag.chunker import chunk_pages, chunk_text
from rag.pdf_loader import Page

# 1000 unique words, so we can check exactly which words land in which chunk.
WORDS = [f"w{i}" for i in range(1000)]
LONG_TEXT = " ".join(WORDS)


def test_empty_text_gives_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_short_text_is_one_chunk():
    assert chunk_text("Hello world.", chunk_size=100, overlap=10) == ["Hello world."]


def test_chunks_respect_max_size():
    chunks = chunk_text(LONG_TEXT, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_no_word_is_lost_or_split():
    chunks = chunk_text(LONG_TEXT, chunk_size=200, overlap=40)
    words_in_chunks = {w for c in chunks for w in c.split()}
    assert words_in_chunks == set(WORDS)  # nothing lost, no "w12" -> "w1"+"2"


def test_neighbouring_chunks_overlap():
    chunks = chunk_text(LONG_TEXT, chunk_size=200, overlap=40)
    for a, b in zip(chunks, chunks[1:]):
        assert set(a.split()) & set(b.split()), "consecutive chunks should share words"


def test_zero_overlap_shares_nothing():
    chunks = chunk_text(LONG_TEXT, chunk_size=200, overlap=0)
    for a, b in zip(chunks, chunks[1:]):
        assert not set(a.split()) & set(b.split())


def test_prefers_sentence_boundary():
    text = "First sentence is here. " + "x " * 100
    chunks = chunk_text(text, chunk_size=40, overlap=0)
    assert chunks[0] == "First sentence is here."


def test_text_without_spaces_terminates_with_hard_cuts():
    # Worst case for the loop: no separators at all, and a large overlap.
    # Reaching the asserts at all proves the loop terminated.
    chunks = chunk_text("a" * 1000, chunk_size=100, overlap=99)
    assert all(len(c) <= 100 for c in chunks)
    assert len(chunks) <= 1000  # advanced at least 1 char per chunk


def test_newline_counts_as_word_boundary():
    # Overlap should never start in the middle of a word after a line wrap.
    text = "\n".join(WORDS)
    for c in chunk_text(text, chunk_size=200, overlap=40):
        assert set(c.split()) <= set(WORDS)


@pytest.mark.parametrize("size, overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_arguments_raise(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=size, overlap=overlap)


def test_chunks_keep_page_metadata_and_never_cross_pages():
    pages = [Page(LONG_TEXT, 1, "a.pdf"), Page("Short page.", 2, "a.pdf")]
    chunks = chunk_pages(pages, chunk_size=200, overlap=40)
    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))
    assert chunks[-1].text == "Short page." and chunks[-1].page_num == 2
    assert all(c.page_num == 1 for c in chunks[:-1])
