"""Shared fixtures. The embedding model is loaded once for the whole run."""

import pytest

from rag.embedder import Embedder
from rag.indexer import build_index


@pytest.fixture(scope="session")
def embedder():
    return Embedder()


@pytest.fixture(scope="session")
def sample_store(embedder):
    return build_index(["data/sample.pdf"], embedder)
