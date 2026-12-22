"""RAGPipeline wires every part together.

    ingest(pdfs):            PDF -> pages -> chunks -> vectors -> saved index
                             (+ a relevance threshold calibrated for this index)
    ask(message, history):   route the message, then one of:
        chat      -> friendly reply, no document facts
        summary   -> map-reduce summary over ALL chunks, cited by page
        question  -> standalone query -> top-k chunks -> grounded answer [n]
                     (-> optional check: is each claim backed by its sources?)

The CLI and the Streamlit app are thin layers over this one class.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from rag.config import Settings, load_settings
from rag.conversation import Route, Turn, route_message
from rag.embedder import Embedder
from rag.faithfulness import FaithfulnessReport, check_answer
from rag.indexer import build_index
from rag.llm import LLMProvider, get_provider
from rag.prompts import SYSTEM_PROMPT, build_prompt, not_found
from rag.summarizer import combine_summaries, summarize_groups
from rag.vector_store import SearchResult, VectorStore

DEFAULT_MIN_SCORE = 0.30  # only for old indexes saved before calibration existed
PREVIEW_CHARS = 500  # start of each document shown to the router

AnswerKind = Literal["answer", "summary", "chat", "not_found"]


@dataclass
class Answer:
    text: str
    sources: list[SearchResult] = field(default_factory=list)  # what the LLM was shown
    used_llm: bool = True  # did the ANSWER step call the LLM? (routing aside)
    kind: AnswerKind = "answer"
    route: Route | None = None
    check: FaithfulnessReport | None = None  # set when answer checking is on

    @property
    def cited_sources(self) -> list[tuple[int, SearchResult]]:
        """(number, source) pairs the answer cites: [2], [1][3] or [1, 3]."""
        nums: set[int] = set()
        for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", self.text):
            nums.update(int(n) for n in group.split(","))
        return [(n, self.sources[n - 1]) for n in sorted(nums) if 1 <= n <= len(self.sources)]

    @property
    def cited_pages(self) -> list[int]:
        """Pages cited summary-style. Models write these many ways:
        [p. 3], [p. 1, p. 2], [p. 1, 4, 9], [p. 5-6], [paper2024.pdf p. 3]."""
        pages: set[int] = set()
        for bracket in re.findall(r"\[([^\[\]]*\bp\.\s*\d[^\[\]]*)\]", self.text):
            # Only numbers AFTER the first "p." (so digits in a file name don't count).
            after = bracket[re.search(r"\bp\.", bracket).end():]
            for start, end in re.findall(r"(\d+)(?:\s*[-–]\s*(\d+))?", after):
                first, last = int(start), int(end or start)
                if last - first <= 50:  # a range, not a typo like "p. 3-300"
                    pages.update(range(first, last + 1))
        return sorted(pages)


class RAGPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        llm: LLMProvider | None = None,
    ):
        self.settings = settings or load_settings()
        self._embedder = embedder
        self._llm = llm
        self.store: VectorStore | None = None
        self._partial_summaries: list[str] | None = None  # map-step cache

    # Created on first use: ingesting shouldn't need an API key, and
    # loading the embedding model takes a few seconds.
    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder(self.settings.embedding_model)
        return self._embedder

    @property
    def llm(self) -> LLMProvider:
        if self._llm is None:
            self._llm = get_provider(self.settings)
        return self._llm

    # ---------- INGEST ----------
    def ingest(self, pdf_paths: list[str | Path], save: bool = True) -> int:
        """Index the PDFs (replacing any previous index). Returns #chunks."""
        s = self.settings
        self.store = build_index(
            pdf_paths, self.embedder, s.chunk_size, s.chunk_overlap, s.skip_references
        )
        self._partial_summaries = None
        if save:
            self.store.save(s.index_dir)
        return len(self.store)

    def load_index(self) -> bool:
        """Load the saved index, if there is one. Returns True if loaded."""
        if not VectorStore.exists(self.settings.index_dir):
            return False
        store = VectorStore.load(self.settings.index_dir)
        if store.model_name != self.embedder.model_name:
            raise ValueError(
                f"Index was built with '{store.model_name}' but the embedder is "
                f"'{self.embedder.model_name}'. Re-run ingest."
            )
        self.store = store
        self._partial_summaries = None
        return True

    @property
    def min_score(self) -> float:
        """Explicit setting > this index's calibrated value > legacy default."""
        if self.settings.min_score is not None:
            return self.settings.min_score
        if self.store is not None and self.store.min_score is not None:
            return self.store.min_score
        return DEFAULT_MIN_SCORE

    def _require_index(self) -> VectorStore:
        if self.store is None or len(self.store) == 0:
            raise RuntimeError("No documents indexed yet. Ingest some PDFs first.")
        return self.store

    # ---------- QUERY ----------
    def retrieve(self, *queries: str) -> list[SearchResult]:
        """Top-k chunks for one or more phrasings of the same question
        (hybrid: embeddings + BM25 keywords, see VectorStore.search_many)."""
        store = self._require_index()
        unique = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))
        return store.search_many(
            self.embedder.embed_queries(unique),
            k=self.settings.top_k,
            query_texts=unique,
            keyword_weight=self.settings.keyword_weight,
        )

    def ask(
        self, message: str, history: list[Turn] | None = None, check: bool | None = None
    ) -> Answer:
        """Answer one chat message, using earlier turns to understand it.

        check: verify the answer's claims against its sources (see
        faithfulness.py). None = use the CHECK_ANSWERS setting.
        """
        if check is None:
            check = self.settings.check_answers
        store = self._require_index()
        route = route_message(
            self.llm, message, history or [], store.doc_names(), self._doc_preview()
        )
        if route.intent == "chat":
            answer = Answer(route.reply, used_llm=False, kind="chat")
        elif route.intent == "summary":
            answer = self.summarize(route.language, request=message)
        else:
            answer = self.answer_question(route.search_query, route.language, message)
            if check and answer.kind == "answer":
                answer.check = self.check(answer)
        answer.route = route
        return answer

    def answer_question(
        self, question: str, language: str = "English", original_message: str | None = None
    ) -> Answer:
        # Search with the rewritten question AND the user's own words.
        results = self.retrieve(question, original_message or question)
        # Layer 1 against hallucination: if nothing beats this index's noise
        # floor, don't ask the LLM at all (it can't invent from nothing).
        relevant = [r for r in results if r.score >= self.min_score]
        if not relevant:
            return Answer(not_found(language), used_llm=False, kind="not_found")
        # Layer 2: the grounded prompt (answer from sources, cite, admit gaps).
        prompt = build_prompt(question, relevant, language, original_message)
        return Answer(self.llm.generate(SYSTEM_PROMPT, prompt), sources=relevant)

    def check(self, answer: Answer) -> FaithfulnessReport:
        """Is every claim in this answer backed by the sources it cites?"""
        return check_answer(self.llm, answer.text, answer.sources)

    def summarize(self, language: str = "English", request: str = "Summarize the documents.") -> Answer:
        store = self._require_index()
        if self._partial_summaries is None:  # map step: once per index
            self._partial_summaries = summarize_groups(self.llm, store.chunks)
        text = combine_summaries(
            self.llm, self._partial_summaries, store.doc_names(), language, request
        )
        return Answer(text, kind="summary")

    def _doc_preview(self) -> str:
        """First words of each document, so the router knows topic and language."""
        store = self._require_index()
        firsts: dict[str, str] = {}
        for c in store.chunks:
            firsts.setdefault(c.source, c.text[:PREVIEW_CHARS])
        return "\n---\n".join(f"[{name}] {text}" for name, text in list(firsts.items())[:3])
