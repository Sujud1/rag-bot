"""All settings in one place, read from environment variables / the .env file.

Secrets (API keys) live only in .env, which is git-ignored. Code never
contains a key, so the repository is safe to publish.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    chunk_size: int = 650
    chunk_overlap: int = 120
    top_k: int = 4
    # Chunks scoring below this cosine similarity are treated as irrelevant.
    # Measured on the sample: unrelated questions <= 0.27, real ones >= 0.42.
    min_score: float = 0.30
    index_dir: Path = PROJECT_ROOT / "index"


def load_settings(env_file: str | Path = PROJECT_ROOT / ".env") -> Settings:
    # Real environment variables win over .env (override=False), which is
    # the usual convention: handy for CI or a one-off `set TOP_K=8`.
    load_dotenv(env_file, override=False)
    d = Settings()
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", d.llm_provider).strip().lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", d.gemini_api_key).strip(),
        gemini_model=os.getenv("GEMINI_MODEL", d.gemini_model).strip(),
        chunk_size=int(os.getenv("CHUNK_SIZE", d.chunk_size)),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", d.chunk_overlap)),
        top_k=int(os.getenv("TOP_K", d.top_k)),
        min_score=float(os.getenv("MIN_SCORE", d.min_score)),
        index_dir=Path(os.getenv("INDEX_DIR", d.index_dir)),
    )
