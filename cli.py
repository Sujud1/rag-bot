"""Command-line interface.

    python cli.py ingest data/sample.pdf     # build the index (no API key needed)
    python cli.py ingest data/               # every PDF in a folder
    python cli.py ask "What is a derangement?"
    python cli.py chat                       # interactive chat with memory
    python cli.py ask "..." --check          # also verify claims against the sources

Debugging tools (no API key needed):
    python cli.py search "What are the main results?"   # top-k chunks + scores
    python cli.py inspect data/sample.pdf --page 1       # extracted page text
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

from rag.conversation import Turn
from rag.llm import LLMError
from rag.pdf_loader import load_pdf
from rag.pipeline import Answer, RAGPipeline


def expand_paths(args: list[str]) -> list[Path]:
    """Accept files, folders and wildcards. (PowerShell doesn't expand *.pdf
    for us the way bash does, so we do it ourselves.)"""
    paths: list[Path] = []
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.pdf")))
        elif any(ch in arg for ch in "*?["):
            paths.extend(Path(m) for m in sorted(glob.glob(arg)))
        else:
            paths.append(p)
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"File not found: {', '.join(missing)}")
    if not paths:
        raise SystemExit("No PDF files found.")
    return paths


def format_answer(answer: Answer) -> str:
    lines = [answer.text]
    if answer.kind == "summary" and answer.cited_pages:
        lines.append(f"\n(Summary of the whole document; pages cited: {', '.join(map(str, answer.cited_pages))})")
    elif answer.sources:
        # Show what the answer cites; if it cited nothing, show everything it was given.
        cited = answer.cited_sources or list(enumerate(answer.sources, start=1))
        lines.append("\nSources:" if answer.cited_sources else "\nPassages consulted:")
        for n, r in cited:
            lines.append(f"  [{n}] {r.chunk.source}, page {r.chunk.page_num} (similarity {r.score:.2f})")
    if answer.check is not None:
        lines.append(f"\nCheck: {answer.check.summary()}")
        for c in answer.check.problems:
            issue = f"invalid citation {c.bad_citations}" if c.bad_citations else c.verdict
            lines.append(f"  ! {issue}: {c.text[:110]}" + (f"  ({c.reason})" if c.reason else ""))
    return "\n".join(lines)


def require_index(pipeline: RAGPipeline) -> None:
    if not pipeline.load_index():
        raise SystemExit("No index found. Run first:  python cli.py ingest data/sample.pdf")


def cmd_ingest(pipeline: RAGPipeline, args) -> None:
    paths = expand_paths(args.paths)
    print(f"Indexing {len(paths)} PDF(s)...")
    n = pipeline.ingest(paths)
    skipped = pipeline.store.skipped_references
    note = f" ({skipped} bibliography chunks skipped)" if skipped else ""
    print(f"Done: {n} chunks saved to {pipeline.settings.index_dir}{note}")


def cmd_ask(pipeline: RAGPipeline, args) -> None:
    require_index(pipeline)
    print(format_answer(pipeline.ask(args.question, check=args.check or None)))


def cmd_search(pipeline: RAGPipeline, args) -> None:
    """Retrieval only, no LLM: see exactly what the bot would be given."""
    require_index(pipeline)
    threshold = pipeline.min_score
    print(f"relevance threshold: {threshold:.3f}  (chunks below it are ignored)\n")
    for i, r in enumerate(pipeline.retrieve(args.question), start=1):
        mark = "ok " if r.score >= threshold else "LOW"
        print(f"{mark} [{i}] {r.score:.3f}  {r.chunk.source} p.{r.chunk.page_num}  (chunk {r.chunk.chunk_id})")
        print("      " + r.chunk.text[:args.chars].replace("\n", " ") + "\n")


def cmd_inspect(pipeline: RAGPipeline, args) -> None:
    """Print the text we extracted from a PDF page (check extraction quality)."""
    pages = {p.page_num: p for p in load_pdf(args.pdf)}
    wanted = [args.page] if args.page else sorted(pages)
    for n in wanted:
        if n not in pages:
            raise SystemExit(f"Page {n} has no extractable text (or doesn't exist).")
        print(f"===== {pages[n].source} | page {n} | {len(pages[n].text)} chars =====")
        print(pages[n].text + "\n")


def cmd_chat(pipeline: RAGPipeline, args) -> None:
    require_index(pipeline)
    print(f"Loaded {len(pipeline.store)} chunks. Ask a question, ask for a summary, or type 'exit'.")
    history: list[Turn] = []
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl+Z / Ctrl+C
            print()
            break
        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            continue
        try:
            answer = pipeline.ask(question, history, check=args.check or None)
            print("\nBot: " + format_answer(answer))
            # Remember the exchange so follow-ups ("and why?") make sense.
            history += [Turn("user", question), Turn("assistant", answer.text)]
        except LLMError as e:
            # A rate limit shouldn't kill the whole chat session.
            print(f"\n[error] {e}")


CHECK_HELP = "check each answer's claims against its sources (one extra LLM call)"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chat with your PDFs (RAG from scratch).")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="index PDF files")
    p.add_argument("paths", nargs="+", help="PDF files, folders or wildcards")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="ask one question")
    p.add_argument("question")
    p.add_argument("--check", action="store_true", help=CHECK_HELP)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("chat", help="interactive chat (remembers the conversation)")
    p.add_argument("--check", action="store_true", help=CHECK_HELP)
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("search", help="debug: show retrieved chunks and scores (no LLM)")
    p.add_argument("question")
    p.add_argument("--chars", type=int, default=200, help="characters of each chunk to show")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("inspect", help="debug: show the extracted text of a PDF")
    p.add_argument("pdf")
    p.add_argument("--page", type=int, help="only this page (1-based)")
    p.set_defaults(func=cmd_inspect)
    return parser


def main(argv: list[str] | None = None, pipeline: RAGPipeline | None = None) -> int:
    # Windows consoles may use a legacy code page that can't print math symbols.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        args.func(pipeline or RAGPipeline(), args)
    except LLMError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
