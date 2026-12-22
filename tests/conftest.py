"""Shared fixtures. The embedding model is loaded once for the whole run."""

import json
import re

import pytest

from rag.conversation import ROUTER_SYSTEM
from rag.embedder import Embedder
from rag.faithfulness import JUDGE_SYSTEM
from rag.indexer import build_index
from rag.summarizer import MAP_SYSTEM, REDUCE_SYSTEM


@pytest.fixture(scope="session")
def embedder():
    return Embedder()


@pytest.fixture(scope="session")
def sample_store(embedder):
    return build_index(["data/sample.pdf"], embedder)


class FakeLLM:
    """Plays every LLM role without API calls, and records each call.

    route: dict the router returns. Default: a plain question, searched as-is.
           Use "{message}" in search_query to echo the user's message.
    verdicts: what the answer-check judge says per claim (a list, or one
           string for all claims). Default: every claim "supported".
    """

    name = "fake"

    def __init__(self, reply="A derangement has no fixed points [1].", route=None, error=None,
                 verdicts="supported"):
        self.reply = reply
        self.verdicts = verdicts
        self.route = route or {"intent": "question", "language": "English", "search_query": "{message}"}
        self.error = error
        self.calls = []  # (role, system, prompt)

    def generate(self, system, prompt, json_mode=False):
        role = {ROUTER_SYSTEM: "router", MAP_SYSTEM: "map", REDUCE_SYSTEM: "reduce",
                JUDGE_SYSTEM: "judge"}.get(system, "answer")
        self.calls.append((role, system, prompt))
        if self.error and role != "router":
            raise self.error
        if role == "router":
            message = prompt.rsplit("Latest user message: ", 1)[-1]
            route = dict(self.route)
            route["search_query"] = route.get("search_query", "").replace("{message}", message)
            return json.dumps(route)
        if role == "map":
            first_page = re.search(r"\[p\. (\d+)\]", prompt)
            return f"- a key point [p. {first_page.group(1) if first_page else '?'}]"
        if role == "judge":
            n = len(re.findall(r"^\d+\. ", prompt.split("Claims:", 1)[1], re.MULTILINE))
            verdicts = [self.verdicts] * n if isinstance(self.verdicts, str) else self.verdicts
            return json.dumps({"claims": [{"id": i + 1, "verdict": v, "reason": "fake"}
                                          for i, v in enumerate(verdicts)]})
        if role == "reduce":
            return "This document is about counting [p. 1]. Key points [p. 4, p. 6]."
        return self.reply

    def roles(self):
        return [c[0] for c in self.calls]


@pytest.fixture
def fake_llm():
    return FakeLLM()
