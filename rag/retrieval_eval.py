"""Measure retrieval quality on its own, with no answer generation involved.

If the right chunk isn't retrieved, no LLM can answer correctly - so we test
this half of the system separately. Each eval file (evals/*.json) names a PDF
and hand-written questions with the page(s) that contain the answer:

- hit@k: fraction of questions where ANY of the top-k chunks is from a
  correct page.
- MRR (mean reciprocal rank): average of 1/rank of the first correct chunk
  (1.0 = always ranked first, 0.5 = typically second, 0 = never found).
- pass@threshold: fraction of questions whose best chunk beats the index's
  calibrated relevance threshold (otherwise the bot would say "not found").

Run:  python -m rag.retrieval_eval                 # raw questions, no API calls
      python -m rag.retrieval_eval --rewrite       # questions rewritten by the LLM router first
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from rag.calibration import off_topic_scores
from rag.config import PROJECT_ROOT
from rag.embedder import Embedder
from rag.vector_store import KEYWORD_WEIGHT, VectorStore

EVALS_DIR = PROJECT_ROOT / "evals"


@dataclass
class EvalRow:
    question: str
    query: str  # what was actually searched (after optional rewriting)
    expected: list[int]
    got: list[int]
    top_score: float
    rank: int | None


@dataclass
class EvalReport:
    hit1: float  # share of questions whose FIRST chunk is from a correct page
    hit_rate: float
    mrr: float
    pass_rate: float  # share of questions whose top score >= threshold
    threshold: float
    rows: list[EvalRow]


def evaluate(
    store: VectorStore,
    embedder: Embedder,
    questions: list[dict],
    k: int = 4,
    rewrite: Callable[[str], str] | None = None,
    keyword_weight: float = KEYWORD_WEIGHT,
) -> EvalReport:
    rows = []
    for q in questions:
        query = rewrite(q["question"]) if rewrite else q["question"]
        # Same as the chatbot: search with the rewrite AND the original words.
        queries = list(dict.fromkeys([query, q["question"]]))
        results = store.search_many(
            embedder.embed_queries(queries), k=k, query_texts=queries, keyword_weight=keyword_weight
        )
        got = [r.chunk.page_num for r in results]
        rank = next((i + 1 for i, p in enumerate(got) if p in q["pages"]), None)
        # The pipeline answers if ANY retrieved chunk passes the threshold.
        top = max(r.score for r in results)
        rows.append(EvalRow(q["question"], query, q["pages"], got, top, rank))
    n = len(rows)
    threshold = store.min_score if store.min_score is not None else 0.0
    return EvalReport(
        hit1=sum(r.rank == 1 for r in rows) / n,
        hit_rate=sum(r.rank is not None for r in rows) / n,
        mrr=sum(1 / r.rank for r in rows if r.rank) / n,
        pass_rate=sum(r.top_score >= threshold for r in rows) / n,
        threshold=threshold,
        rows=rows,
    )


def load_eval(path: str | Path) -> dict:
    """An eval file: {"pdf": ..., "questions": [{"question", "pages"}, ...]}."""
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    spec["pdf_path"] = PROJECT_ROOT / spec["pdf"]
    return spec


def available_evals() -> list[dict]:
    """Eval files whose PDF is present (some PDFs can't be redistributed)."""
    specs = [load_eval(p) for p in sorted(EVALS_DIR.glob("*.json"))]
    return [s for s in specs if s["pdf_path"].exists()]


def _router_rewriter(store: VectorStore):
    """Rewrite each question with the same LLM router the chatbot uses."""
    from rag.conversation import route_message
    from rag.llm import get_provider
    from rag.config import load_settings

    llm = get_provider(load_settings())
    preview = "\n---\n".join(
        {c.source: f"[{c.source}] {c.text[:500]}" for c in reversed(store.chunks)}.values()
    )

    def rewrite(question: str) -> str:
        return route_message(llm, question, [], store.doc_names(), preview).search_query

    return rewrite


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from rag.indexer import build_index

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", help="eval JSON files (default: all with a PDF present)")
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--rewrite", action="store_true", help="rewrite questions with the LLM router (uses the API)")
    parser.add_argument("--model", help="embedding model to evaluate (default: the configured one)")
    parser.add_argument("--keyword-weight", type=float, default=KEYWORD_WEIGHT,
                        help=f"BM25 weight in hybrid search (0 = embeddings only; default {KEYWORD_WEIGHT})")
    parser.add_argument("--keep-references", action="store_true", help="don't drop bibliography chunks")
    args = parser.parse_args()

    from rag.config import load_settings

    embedder = Embedder(args.model or load_settings().embedding_model)
    specs = [load_eval(f) for f in args.files] if args.files else available_evals()
    for spec in specs:
        store = build_index([spec["pdf_path"]], embedder, skip_references=not args.keep_references)
        rewrite = _router_rewriter(store) if args.rewrite else None
        report = evaluate(store, embedder, spec["questions"], k=args.k, rewrite=rewrite,
                          keyword_weight=args.keyword_weight)

        print(f"\n=== {spec['pdf']}  ({len(store)} chunks, {store.skipped_references} reference "
              f"chunks skipped, model {embedder.model_name}, keyword weight {args.keyword_weight})")
        for r in report.rows:
            mark = f"rank {r.rank}" if r.rank else "MISS  "
            gate = "" if r.top_score >= report.threshold else "  <- below threshold"
            print(f"[{mark}] top {r.top_score:.2f} expected p{r.expected} got p{r.got}  {r.question[:55]}{gate}")
            if r.query != r.question:
                print(f"           searched: {r.query[:100]}")
        off = off_topic_scores(store.vectors, embedder)
        on = [r.top_score for r in report.rows]
        print(f"hit@1: {report.hit1:.0%}   hit@{args.k}: {report.hit_rate:.0%}   MRR: {report.mrr:.2f}   "
              f"pass@threshold: {report.pass_rate:.0%}")
        print(f"calibrated threshold {report.threshold:.3f} | on-topic top-1: min {min(on):.2f}, "
              f"median {np.median(on):.2f} | off-topic top-1: max {off.max():.2f}, median {np.median(off):.2f}")
