from rag.chunker import Chunk
from rag.summarizer import (
    MAP_SYSTEM,
    REDUCE_SYSTEM,
    combine_summaries,
    group_chunks,
    summarize_groups,
)
from tests.conftest import FakeLLM


def chunks(n, source="a.pdf", size=100, start=0):
    return [Chunk("x" * size, source, i // 3 + 1, start + i) for i in range(n)]


def test_groups_respect_size_and_keep_reading_order():
    cs = chunks(10, size=100)
    groups = group_chunks(list(reversed(cs)), max_chars=350)
    assert [len(g) for g in groups] == [3, 3, 3, 1]
    assert [c.chunk_id for g in groups for c in g] == list(range(10))


def test_groups_never_mix_documents():
    cs = chunks(2, "a.pdf") + chunks(2, "b.pdf", start=2)
    groups = group_chunks(cs, max_chars=10_000)
    assert [{c.source for c in g} for g in groups] == [{"a.pdf"}, {"b.pdf"}]


def test_one_oversized_chunk_still_forms_a_group():
    assert len(group_chunks(chunks(1, size=50_000), max_chars=1000)) == 1


def test_map_step_makes_one_call_per_group_with_page_labels():
    llm = FakeLLM()
    partials = summarize_groups(llm, chunks(9, size=5000))  # 45k chars -> 4 groups
    assert len(partials) == len(group_chunks(chunks(9, size=5000)))
    assert all(c[1] == MAP_SYSTEM for c in llm.calls)
    assert "[p. 1]" in llm.calls[0][2] and "Part 1 of" in llm.calls[0][2]


def test_map_labels_include_file_name_when_several_documents():
    llm = FakeLLM()
    summarize_groups(llm, chunks(1, "a.pdf") + chunks(1, "b.pdf", start=1))
    assert "[a.pdf p. 1]" in llm.calls[0][2]


def test_reduce_step_asks_for_users_language():
    llm = FakeLLM()
    combine_summaries(llm, ["- p1 [p. 1]", "- p2 [p. 2]"], ["a.pdf"], "Hebrew", "סכם")
    system, prompt = llm.calls[0][1], llm.calls[0][2]
    assert system == REDUCE_SYSTEM
    assert "Write the summary in Hebrew." in prompt
    assert "Part 1:\n- p1 [p. 1]" in prompt and "Part 2:" in prompt
