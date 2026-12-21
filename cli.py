"""Step 8: command-line interface.

    python cli.py ingest data/sample.pdf     # build the index (no API key needed)
    python cli.py ingest data/               # every PDF in a folder
    python cli.py ask "What is a derangement?"
    python cli.py chat                       # interactive Q&A loop
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

from rag.llm import LLMError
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
    if answer.cited_sources:
        lines.append("\nSources:")
        for n, r in answer.cited_sources:
            lines.append(f"  [{n}] {r.chunk.source}, page {r.chunk.page_num} (similarity {r.score:.2f})")
    return "\n".join(lines)


def require_index(pipeline: RAGPipeline) -> None:
    if not pipeline.load_index():
        raise SystemExit("No index found. Run first:  python cli.py ingest data/sample.pdf")


def cmd_ingest(pipeline: RAGPipeline, args) -> None:
    paths = expand_paths(args.paths)
    print(f"Indexing {len(paths)} PDF(s)...")
    n = pipeline.ingest(paths)
    print(f"Done: {n} chunks saved to {pipeline.settings.index_dir}")


def cmd_ask(pipeline: RAGPipeline, args) -> None:
    require_index(pipeline)
    print(format_answer(pipeline.ask(args.question)))


def cmd_chat(pipeline: RAGPipeline, args) -> None:
    require_index(pipeline)
    print(f"Loaded {len(pipeline.store)} chunks. Ask a question (or 'exit').")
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
            print("\nBot: " + format_answer(pipeline.ask(question)))
        except LLMError as e:
            # A rate limit shouldn't kill the whole chat session.
            print(f"\n[error] {e}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chat with your PDFs (RAG from scratch).")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="index PDF files")
    p.add_argument("paths", nargs="+", help="PDF files, folders or wildcards")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="ask one question")
    p.add_argument("question")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("chat", help="interactive chat")
    p.set_defaults(func=cmd_chat)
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
