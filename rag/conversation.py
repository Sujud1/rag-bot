"""Conversation layer: decide what the user wants BEFORE searching.

Plain RAG embeds the raw message and searches. That breaks for:
- greetings ("hi!")              -> nothing to search for
- whole-document requests ("summarize the paper", "what is this file about?")
                                 -> no single chunk is similar to that
- follow-ups ("and why is that?") -> the message alone has no topic
- other languages                -> an English index won't match Hebrew words

So one LLM call (the "router") reads the chat history plus the new message
and returns: an intent, the user's language, and a standalone search query
rewritten in the documents' language. If that call fails, simple keyword
rules take over, so the bot still works (less cleverly).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from rag.llm import LLMError, LLMProvider

Intent = Literal["chat", "summary", "question"]
INTENTS = ("chat", "summary", "question")
MAX_HISTORY_TURNS = 6  # recent turns given to the router (older ones rarely matter)


@dataclass(frozen=True)
class Turn:
    role: Literal["user", "assistant"]
    text: str


@dataclass(frozen=True)
class Route:
    intent: Intent
    language: str  # language of the user's message, e.g. "English", "Hebrew"
    search_query: str  # standalone query in the documents' language (for "question")
    reply: str = ""  # ready-made reply for "chat" (greetings, thanks, ...)


ROUTER_SYSTEM = """You are the routing step of a chatbot that answers questions about the user's documents.
Read the conversation and the user's latest message, then return a JSON object with exactly these keys:

"intent": one of
  "chat"     - ONLY greetings, thanks, goodbyes, or questions about the assistant itself ("what can you do?").
  "summary"  - the user wants an overview of a whole document: "summarize", "what is this file about?",
               "explain the paper", "give me an overview", "tl;dr", in any language.
  "question" - every request for information, INCLUDING questions unrelated to the documents
               (e.g. "what is the capital of France?"). Never answer those yourself; route them as "question".
"language": the language the latest message is written in, as an English name (e.g. "English", "Hebrew", "Arabic").
"search_query": for "question" only (otherwise ""). Rewrite the latest message as ONE standalone, specific search
  query in the SAME LANGUAGE AS THE DOCUMENTS (translate if needed), to find the passages that answer it:
  - resolve references like "it", "that", "the second one" using the conversation;
  - ALWAYS make vague words concrete using the document preview, even if the message is already standalone.
    E.g. for a paper about AI tutors: "What method does the paper propose?" ->
    "What approach, intervention or experimental design does the study use to test AI tutors?";
    "What are the main results?" -> "What did the study find: effects of the AI tutors on practice grades and exam performance?"
  - Never put the file name, the document's title or author names in search_query (they match title pages and
    reference lists instead of content), unless the user asks about them.
"reply": for "chat" only (otherwise ""). A short, friendly reply in the user's language. You may say which documents
  are loaded and that you can answer questions about them or summarize them. Never state facts - neither about
  the documents nor general knowledge.

Return only the JSON object."""


def build_router_prompt(message: str, history: list[Turn], doc_names: list[str], doc_preview: str) -> str:
    # Stated explicitly: left to infer it, the model sometimes keeps the
    # query in the user's language, which an English index can't match.
    doc_language = detect_language(doc_preview) if doc_preview else "English"
    lines = [
        f"Documents loaded: {', '.join(doc_names) or '(none)'}",
        f"The documents are written in {doc_language}: search_query MUST be in {doc_language}.",
    ]
    if doc_preview:
        lines.append(f"Start of the documents (to know their language and topic):\n<<<\n{doc_preview}\n>>>")
    if history:
        lines.append("Conversation so far:")
        for t in history[-MAX_HISTORY_TURNS:]:
            # Long answers are trimmed: the router only needs the gist.
            text = t.text if len(t.text) < 600 else t.text[:600] + " ..."
            lines.append(f"{t.role.upper()}: {text}")
    lines.append(f"Latest user message: {message}")
    return "\n\n".join(lines)


def parse_route(raw: str, message: str) -> Route:
    """Parse the router's JSON defensively; never trust it blindly."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)  # tolerate ```json fences
    data = json.loads(match.group(0) if match else raw)
    intent = data.get("intent") if data.get("intent") in INTENTS else "question"
    language = str(data.get("language") or "English").strip() or "English"
    query = str(data.get("search_query") or "").strip() or message
    reply = str(data.get("reply") or "").strip()
    if intent == "chat" and not reply:
        intent = "question"  # a chat route without a reply is useless; search instead
    return Route(intent, language, query, reply)


# ---------- Fallback: keyword rules (used if the router call fails) ----------

_GREETING = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|good (morning|evening)|שלום|היי|תודה|مرحبا|شكرا)\b[\s!.?]*$",
    re.IGNORECASE,
)
_SUMMARY = re.compile(
    r"summar|overview|tl;?dr|what is (this|the) (file|document|paper|pdf) about|"
    r"explain (this|the) (file|document|paper|pdf)|סכם|סיכום|על מה|ملخص|لخص",
    re.IGNORECASE,
)
_HEBREW = re.compile(r"[\u0590-\u05FF]")
_ARABIC = re.compile(r"[\u0600-\u06FF]")


def detect_language(text: str) -> str:
    if _HEBREW.search(text):
        return "Hebrew"
    if _ARABIC.search(text):
        return "Arabic"
    return "English"


def heuristic_route(message: str) -> Route:
    language = detect_language(message)
    if _GREETING.match(message):
        reply = {
            "Hebrew": "שלום! שאלו אותי כל שאלה על המסמכים, או בקשו סיכום.",
            "Arabic": "مرحبا! اسألني أي سؤال عن المستندات، أو اطلب ملخصا.",
        }.get(language, "Hi! Ask me anything about your documents, or ask for a summary.")
        return Route("chat", language, message, reply)
    if _SUMMARY.search(message):
        return Route("summary", language, message)
    return Route("question", language, message)


def route_message(
    llm: LLMProvider,
    message: str,
    history: list[Turn],
    doc_names: list[str],
    doc_preview: str = "",
) -> Route:
    try:
        raw = llm.generate(
            ROUTER_SYSTEM,
            build_router_prompt(message, history, doc_names, doc_preview),
            json_mode=True,
        )
        return parse_route(raw, message)
    except (LLMError, ValueError, AttributeError):
        # LLM unavailable or returned junk: keyword rules are better than failing.
        return heuristic_route(message)
