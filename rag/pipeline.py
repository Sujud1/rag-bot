"""Step 7b: RAGPipeline wires every part together.

    ingest(pdfs):  PDF -> pages -> chunks -> vectors -> saved index
    ask(question): question -> vector -> top-k chunks -> prompt -> LLM -> Answer

The CLI and the Streamlit app are thin layers over this one class.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from rag.config import Settings, load_settings
from rag.embedder import Embedder
from rag.indexer import build_index
from rag.llm import LLMProvider, get_provider
from rag.prompts import NOT_FOUND, SYSTEM_PROMPT, build_prompt
from rag.vector_store import SearchResult, VectorStore


@dataclass
class Answer:
    text: str
    sources: list[SearchResult] = field(default_factory=list)  # what the LLM was shown
    used_llm: bool = True

    @property
    def cited_sources(self) -> list[tuple[int, SearchResult]]:
        """(number, source) pairs the answer actually cites, e.g. [2] -> 2."""
        nums = sorted({int(n) for n in re.findall(r"\[(\d+)\]", self.text)})
        return [(n, self.sources[n - 1]) for n in nums if 1 <= n <= len(self.sources)]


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

    # Created on first use: ingesting shouldn't need an API key, and
    # loading the embedding model takes a few seconds.
    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder()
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
        self.store = build_index(pdf_paths, self.embedder, s.chunk_size, s.chunk_overlap)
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
        return True

    # ---------- QUERY ----------
    def retrieve(self, question: str) -> list[SearchResult]:
        if self.store is None or len(self.store) == 0:
            raise RuntimeError("No documents indexed yet. Ingest some PDFs first.")
        return self.store.search(self.embedder.embed_query(question), k=self.settings.top_k)

    def ask(self, question: str) -> Answer:
        results = self.retrieve(question)
        # Layer 1 against hallucination: if nothing is even close, don't ask
        # the LLM at all (saves an API call and can't produce a made-up answer).
        relevant = [r for r in results if r.score >= self.settings.min_score]
        if not relevant:
            return Answer(NOT_FOUND, sources=[], used_llm=False)
        # Layer 2: the grounded prompt (answer only from sources, or say so).
        text = self.llm.generate(SYSTEM_PROMPT, build_prompt(question, relevant))
        return Answer(text, sources=relevant)
