"""Step 5: measure retrieval quality on its own, with no LLM involved.

If the right chunk isn't retrieved, no LLM can answer correctly - so we test
this half of the system separately. For each hand-written question we know
which page(s) contain the answer, and we report two standard metrics:

- hit@k: fraction of questions where ANY of the top-k chunks is from a
  correct page.
- MRR (mean reciprocal rank): average of 1/rank of the first correct chunk
  (1.0 = always ranked first, 0.5 = typically second, 0 = never found).

Run:  python -m rag.retrieval_eval
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from rag.embedder import Embedder
from rag.vector_store import VectorStore

QUESTIONS_FILE = Path(__file__).parent.parent / "evals" / "retrieval_questions.json"


@dataclass
class EvalReport:
    hit_rate: float
    mrr: float
    rows: list[tuple[str, list[int], list[int], int | None]]  # q, expected, got, rank


def evaluate(store: VectorStore, embedder: Embedder, questions: list[dict], k: int = 4) -> EvalReport:
    rows = []
    hits, reciprocal_ranks = 0, 0.0
    for q in questions:
        results = store.search(embedder.embed_query(q["question"]), k=k)
        got = [r.chunk.page_num for r in results]
        rank = next((i + 1 for i, p in enumerate(got) if p in q["pages"]), None)
        if rank:
            hits += 1
            reciprocal_ranks += 1 / rank
        rows.append((q["question"], q["pages"], got, rank))
    n = len(questions)
    return EvalReport(hits / n, reciprocal_ranks / n, rows)


def load_questions(path: str | Path = QUESTIONS_FILE) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from rag.indexer import build_index

    k = 4
    embedder = Embedder()
    store = build_index(["data/sample.pdf"], embedder)
    report = evaluate(store, embedder, load_questions(), k=k)

    for question, expected, got, rank in report.rows:
        mark = f"rank {rank}" if rank else "MISS  "
        print(f"[{mark}] expected p{expected} got p{got}  {question[:60]}")
    print(f"\nhit@{k}: {report.hit_rate:.0%}   MRR: {report.mrr:.2f}   ({len(store)} chunks)")

    # What does an off-topic question look like? Low scores = "not in the PDF".
    for q in ["What is the capital of France?", "How do I bake sourdough bread?"]:
        best = store.search(embedder.embed_query(q), k=1)[0]
        print(f"off-topic best score {best.score:.2f}: {q}")
