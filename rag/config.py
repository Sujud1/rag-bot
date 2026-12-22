"""All settings in one place, read from environment variables / the .env file.

Secrets (API keys) live only in .env, which is git-ignored. Code never
contains a key, so the repository is safe to publish.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from rag.embedder import DEFAULT_MODEL

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    anthropic_api_key: str = ""  # optional: `ant auth login` works without one
    claude_model: str = "claude-opus-5-5"
    claude_effort: str = "medium"  # low | medium | high
    embedding_model: str = DEFAULT_MODEL
    chunk_size: int = 650
    chunk_overlap: int = 120
    top_k: int = 4
    # Hybrid search: weight of BM25 keyword matching next to embeddings (0 = off).
    keyword_weight: float = 0.15
    # Leave bibliography chunks out of the index (see references.py).
    skip_references: bool = True
    # Check each answer's claims against its sources (one extra LLM call).
    check_answers: bool = False
    # Chunks scoring below this cosine similarity are treated as irrelevant.
    # None = "auto": use the threshold calibrated for each index at ingest
    # time (see calibration.py). A number here overrides it everywhere.
    min_score: float | None = None
    index_dir: Path = PROJECT_ROOT / "index"

    @property
    def llm_model(self) -> str:
        """The model name of whichever provider is selected."""
        return self.claude_model if self.llm_provider in {"claude", "anthropic"} else self.gemini_model


def _optional_float(value: str | None) -> float | None:
    if value is None or value.strip().lower() in {"", "auto"}:
        return None
    return float(value)


def _bool(value: str | None, default: bool) -> bool:
    if value is None or not value.strip():
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def load_settings(env_file: str | Path = PROJECT_ROOT / ".env") -> Settings:
    # Real environment variables win over .env (override=False), which is
    # the usual convention: handy for CI or a one-off `set TOP_K=8`.
    load_dotenv(env_file, override=False)
    d = Settings()
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", d.llm_provider).strip().lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", d.gemini_api_key).strip(),
        gemini_model=os.getenv("GEMINI_MODEL", d.gemini_model).strip(),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", d.anthropic_api_key).strip(),
        claude_model=os.getenv("CLAUDE_MODEL", d.claude_model).strip(),
        claude_effort=os.getenv("CLAUDE_EFFORT", d.claude_effort).strip().lower(),
        embedding_model=os.getenv("EMBEDDING_MODEL", d.embedding_model).strip(),
        chunk_size=int(os.getenv("CHUNK_SIZE", d.chunk_size)),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", d.chunk_overlap)),
        top_k=int(os.getenv("TOP_K", d.top_k)),
        keyword_weight=float(os.getenv("KEYWORD_WEIGHT", d.keyword_weight)),
        skip_references=_bool(os.getenv("SKIP_REFERENCES"), d.skip_references),
        check_answers=_bool(os.getenv("CHECK_ANSWERS"), d.check_answers),
        min_score=_optional_float(os.getenv("MIN_SCORE")),
        index_dir=Path(os.getenv("INDEX_DIR", d.index_dir)),
    )
