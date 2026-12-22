"""Measure ANSWER quality end to end: ask every eval question, then check
each answer's claims against its sources (see faithfulness.py).

retrieval_eval.py asks "did we find the right passages?"; this asks "did
the bot then say only what those passages support?". Per document:

- answered:      questions that got an answer (not "not found")
- faithfulness:  average share of claims supported by their sources
- fully faithful: answers with no unsupported or partial claim
- cited:         share of factual claims that carry a citation [n]

Uses the API: about 3 LLM calls per question (route, answer, judge).
Run:  python -m rag.answer_eval                  # all evals with a PDF present
      python -m rag.answer_eval --limit 3        # first 3 questions per document
      python -m rag.answer_eval --pause 0        # no pacing (paid tiers)

Gemini's free tier allows 15 requests per minute, so by default we pause
13 s between questions (3 calls each). A question that still fails is
reported as an error instead of stopping the whole run.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field

from rag.llm import LLMError
from rag.pipeline import Answer, RAGPipeline


@dataclass
class QuestionResult:
    question: str
    answer: Answer | None  # None if the LLM call failed
    error: str = ""


@dataclass
class AnswerEvalReport:
    results: list[QuestionResult] = field(default_factory=list)

    @property
    def answered(self) -> list[QuestionResult]:
        return [r for r in self.results if r.answer and r.answer.kind == "answer"]

    @property
    def checked(self) -> list[QuestionResult]:
        return [r for r in self.answered if r.answer.check and r.answer.check.score is not None]

    @property
    def faithfulness(self) -> float | None:
        scores = [r.answer.check.score for r in self.checked]
        return sum(scores) / len(scores) if scores else None

    @property
    def fully_faithful(self) -> float | None:
        if not self.checked:
            return None
        return sum(not r.answer.check.problems for r in self.checked) / len(self.checked)

    @property
    def cited_rate(self) -> float | None:
        facts = [c for r in self.checked for c in r.answer.check.factual]
        return sum(bool(c.cited) for c in facts) / len(facts) if facts else None


def evaluate_answers(
    pipeline: RAGPipeline, questions: list[str], pause: float = 0.0
) -> AnswerEvalReport:
    report = AnswerEvalReport()
    for i, q in enumerate(questions):
        if i and pause:
            time.sleep(pause)  # stay under the provider's requests-per-minute limit
        try:
            report.results.append(QuestionResult(q, pipeline.ask(q, check=True)))
        except LLMError as e:
            report.results.append(QuestionResult(q, None, str(e)))
    return report


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def print_report(name: str, report: AnswerEvalReport) -> None:
    print(f"\n=== {name}")
    for r in report.results:
        a = r.answer
        if a is None:
            print(f"[{'error':>9}] {r.question[:70]}\n            {r.error}")
            continue
        if a.kind != "answer":
            print(f"[{a.kind:9}] {r.question[:70]}")
            continue
        verdict = a.check.summary() if a.check else "not checked"
        print(f"[{_pct(a.check.score if a.check else None):>9}] {r.question[:70]}\n            {verdict}")
        for c in a.check.problems if a.check else []:
            print(f"            ! {c.verdict}: {c.text[:90]}  ({c.reason})")
    n = len(report.results)
    print(f"answered {len(report.answered)}/{n}   faithfulness {_pct(report.faithfulness)}   "
          f"fully faithful {_pct(report.fully_faithful)}   cited {_pct(report.cited_rate)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from rag.retrieval_eval import available_evals, load_eval

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", help="eval JSON files (default: all with a PDF present)")
    parser.add_argument("--limit", type=int, help="only the first N questions per document")
    parser.add_argument("--pause", type=float, default=13.0,
                        help="seconds between questions (default 13: Gemini free tier = 15 requests/min)")
    args = parser.parse_args()

    specs = [load_eval(f) for f in args.files] if args.files else available_evals()
    for spec in specs:
        pipeline = RAGPipeline()
        pipeline.ingest([spec["pdf_path"]], save=False)  # never touches the saved index
        questions = [q["question"] for q in spec["questions"]][: args.limit]
        print_report(spec["pdf"], evaluate_answers(pipeline, questions, args.pause))
