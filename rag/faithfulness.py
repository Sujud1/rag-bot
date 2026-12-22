"""Check answers automatically: is every claim backed by the sources it cites?

Retrieval evals (retrieval_eval.py) tell us whether the right passages were
FOUND. This module checks the other half: whether the ANSWER stays faithful
to them - the property that makes RAG trustworthy. Two layers:

1. Free, deterministic checks (no LLM):
   - split the answer into claims (sentences / bullet points),
   - find each claim's citations [n],
   - flag citations to sources that don't exist ([7] when 4 were shown).
2. An LLM judge (one extra call per answer): given the numbered sources and
   the numbered claims, label each claim
     supported    - the cited sources say this
     partial      - they support part of it; something was added or changed
     unsupported  - the sources don't say this (a hallucination)
     no_claim     - not a factual claim ("The documents don't cover X.")
   Uncited claims are judged against ALL the sources shown, and marked so we
   can report them separately.

Score = supported claims / factual claims (partial counts half).

A judge is itself an LLM, so it can be wrong; asking it about ONE short claim
against ONE short passage at a time (rather than "is this answer good?") is
what makes it reasonably reliable. Treat the score as a smoke alarm, not proof.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from rag.llm.base import LLMError, LLMProvider
from rag.prompts import format_sources
from rag.vector_store import SearchResult

Verdict = str  # supported | partial | unsupported | no_claim | unchecked
VERDICTS = {"supported", "partial", "unsupported", "no_claim"}

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SENTENCE_END = re.compile(r"(?<=[.!?。])\s+(?=\S)")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_LEADING_CITATIONS = re.compile(r"^(?:\[\d+(?:\s*,\s*\d+)*\]\s*)+")


def _numbers(text: str) -> set[int]:
    return {int(n) for g in _CITATION.findall(text) for n in g.split(",")}


def strip_citations(text: str) -> str:
    """'No fixed points [2].' -> 'No fixed points.'"""
    return re.sub(r"\s+([.,;:!?])", r"\1", _CITATION.sub("", text)).strip()

JUDGE_SYSTEM = """You check whether an AI assistant's answer is faithful to its sources.

You get numbered sources and the answer split into numbered claims. Each claim lists the sources it cites ("cites: none" means it cites nothing).
For every claim, decide using ONLY the sources (never your own knowledge):
- "supported": the cited sources state this, or it follows directly from them (paraphrase and translation are fine).
- "partial": the sources support part of the claim, but some detail (a number, a name, a cause, a scope) is not in them or is changed.
- "unsupported": the cited sources do not say this, or contradict it.
- "no_claim": not a factual claim about the topic, e.g. a greeting, a question back, or a statement that the documents don't cover something.
If a claim cites nothing, judge it against all the sources.

Reply with JSON only: {"claims": [{"id": 1, "verdict": "supported", "reason": "<= 15 words"}, ...]} with one entry per claim."""


@dataclass
class ClaimCheck:
    text: str
    cited: list[int]  # source numbers the claim cites
    verdict: Verdict = "unchecked"
    reason: str = ""
    bad_citations: list[int] = field(default_factory=list)  # cited numbers with no such source


@dataclass
class FaithfulnessReport:
    claims: list[ClaimCheck]
    judged: bool  # False if the judge call failed or was skipped

    @property
    def factual(self) -> list[ClaimCheck]:
        return [c for c in self.claims if c.verdict != "no_claim"]

    @property
    def score(self) -> float | None:
        """Share of factual claims that are supported (partial = half). None if not judged."""
        if not self.judged:
            return None
        facts = self.factual
        if not facts:
            return 1.0
        points = sum(1.0 if c.verdict == "supported" else 0.5 if c.verdict == "partial" else 0.0
                     for c in facts)
        return points / len(facts)

    @property
    def problems(self) -> list[ClaimCheck]:
        """Claims a reader should double-check."""
        return [c for c in self.claims if c.verdict in {"unsupported", "partial"} or c.bad_citations]

    @property
    def uncited(self) -> list[ClaimCheck]:
        return [c for c in self.factual if not c.cited]

    def summary(self) -> str:
        if not self.judged:
            return "Answer check unavailable."
        facts = self.factual
        supported = sum(c.verdict == "supported" for c in facts)
        text = f"{supported}/{len(facts)} claims supported by the sources"
        extra = []
        if n := sum(c.verdict == "partial" for c in facts):
            extra.append(f"{n} partly")
        if n := sum(c.verdict == "unsupported" for c in facts):
            extra.append(f"{n} unsupported")
        if n := sum(bool(c.bad_citations) for c in self.claims):
            extra.append(f"{n} with invalid citations")
        return text + (f" ({', '.join(extra)})" if extra else "")


def split_claims(answer: str) -> list[ClaimCheck]:
    """Answer text -> claims: one per sentence or bullet, with its citations.

    A citation written after the full stop ("... results. [2] Next ...")
    belongs to the sentence before it, so it is moved back to that claim.
    """
    claims: list[ClaimCheck] = []
    for line in answer.splitlines():
        line = _BULLET.sub("", line).strip()
        if not line:
            continue
        for sentence in _SENTENCE_END.split(line):
            sentence = sentence.strip()
            leading = _LEADING_CITATIONS.match(sentence)
            if leading and claims:
                claims[-1].cited = sorted(set(claims[-1].cited) | _numbers(leading.group(0)))
                sentence = sentence[leading.end():].strip()
            cited = sorted(_numbers(sentence))
            bare = strip_citations(sentence).strip(" .;:,")
            if not bare:
                continue
            if len(bare.split()) < 3 and not cited:  # headings like "Key results:"
                continue
            claims.append(ClaimCheck(text=sentence, cited=cited))
    return claims


def build_judge_prompt(claims: list[ClaimCheck], sources: list[SearchResult]) -> str:
    lines = [f"Sources:\n\n{format_sources(sources)}", "Claims:"]
    for i, c in enumerate(claims, start=1):
        cites = ", ".join(f"[{n}]" for n in c.cited) or "none"
        lines.append(f"{i}. {strip_citations(c.text)}  (cites: {cites})")
    return "\n".join(lines)


def _parse_verdicts(raw: str, n: int) -> dict[int, tuple[str, str]]:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    data = json.loads(match.group(0) if match else raw)
    out = {}
    for item in data.get("claims", []):
        try:
            i = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        verdict = str(item.get("verdict", "")).strip().lower()
        if 1 <= i <= n and verdict in VERDICTS:
            out[i] = (verdict, str(item.get("reason", ""))[:200])
    return out


def check_answer(
    llm: LLMProvider | None, answer: str, sources: list[SearchResult]
) -> FaithfulnessReport:
    """Run both layers. With llm=None only the deterministic checks run."""
    claims = split_claims(answer)
    for c in claims:
        c.bad_citations = [n for n in c.cited if not 1 <= n <= len(sources)]
    if llm is None or not claims or not sources:
        return FaithfulnessReport(claims, judged=False)
    try:
        raw = llm.generate(JUDGE_SYSTEM, build_judge_prompt(claims, sources), json_mode=True)
        verdicts = _parse_verdicts(raw, len(claims))
    except (LLMError, ValueError, AttributeError):
        return FaithfulnessReport(claims, judged=False)
    if not verdicts:
        return FaithfulnessReport(claims, judged=False)
    for i, c in enumerate(claims, start=1):
        # A claim the judge skipped counts as unsupported: we can't vouch for it.
        c.verdict, c.reason = verdicts.get(i, ("unsupported", "not judged"))
    return FaithfulnessReport(claims, judged=True)
