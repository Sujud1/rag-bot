"""Step 9: Streamlit web UI.   Run:  streamlit run app.py

Streamlit re-runs this whole script from top to bottom on every click or
message. So anything that must survive between runs lives in
st.session_state (per browser tab), and anything expensive to create is
wrapped in @st.cache_resource (created once, shared by all tabs).
"""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path

import streamlit as st

from rag.config import PROJECT_ROOT, load_settings
from rag.conversation import Turn
from rag.embedder import Embedder
from rag.llm import LLMError
from rag.pipeline import Answer, RAGPipeline
from rag.vector_store import KEYWORD_WEIGHT

SAMPLE_PDF = PROJECT_ROOT / "data" / "sample.pdf"

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder(model_name: str) -> Embedder:
    # Loading the model takes seconds; without caching it would reload on
    # every single interaction.
    return Embedder(model_name)


def get_pipeline() -> RAGPipeline:
    if "pipeline" not in st.session_state:
        settings = load_settings()
        pipeline = RAGPipeline(settings, embedder=get_embedder(settings.embedding_model))
        # Reuse the index built by `python cli.py ingest`, if there is one.
        try:
            pipeline.load_index()
        except ValueError:
            pass  # index from another embedding model: user can re-index
        st.session_state.pipeline = pipeline
        st.session_state.messages = []  # chat history: dicts with role/answer
    return st.session_state.pipeline


def index_files(pipeline: RAGPipeline, paths: list[Path]) -> None:
    with st.spinner(f"Indexing {len(paths)} PDF(s)..."):
        # save=False: web uploads live in this browser session only and
        # don't overwrite the CLI's saved index on disk.
        n = pipeline.ingest(paths, save=False)
    st.session_state.messages = []
    st.toast(f"Indexed {n} chunks")


def save_uploads(uploads) -> list[Path]:
    """Write uploaded files to a temp folder, keeping their real names
    (so citations say 'lecture3.pdf', not a random temp name)."""
    folder = Path(tempfile.mkdtemp(prefix="rag-uploads-"))
    paths = []
    for f in uploads:
        path = folder / Path(f.name).name  # .name strips any directory parts
        path.write_bytes(f.getvalue())
        paths.append(path)
    return paths


def render_answer(answer: Answer) -> None:
    st.markdown(answer.text)
    if answer.kind == "not_found":
        st.caption("No passage was similar enough to the question, so the LLM was not asked to answer.")
    elif answer.kind == "summary" and answer.cited_pages:
        st.caption(
            "Summary of the whole document (map-reduce over all chunks) · pages cited: "
            + ", ".join(map(str, answer.cited_pages))
        )
    elif answer.sources:
        # Show what the answer cites; if it cited nothing, show all it was given.
        cited = answer.cited_sources or list(enumerate(answer.sources, start=1))
        label = "Sources" if answer.cited_sources else "Passages consulted"
        with st.expander(f"{label} ({len(cited)})"):
            for n, r in cited:
                st.markdown(
                    f"**[{n}] {r.chunk.source}, page {r.chunk.page_num}**"
                    f" · similarity {r.score:.2f}"
                )
                st.text(r.chunk.text)
    if answer.check is not None:
        render_check(answer.check)


VERDICT_ICONS = {"supported": "✅", "partial": "🟡", "unsupported": "❌", "no_claim": "💬", "unchecked": "❔"}


def render_check(report) -> None:
    """Answer check: one line, plus each claim's verdict in an expander."""
    score = report.score
    if score is None:
        st.caption("Answer check unavailable (the judge call failed).")
        return
    show = st.success if not report.problems else st.warning
    show(f"Answer check: {report.summary()}", icon="🔎")
    with st.expander("Claim-by-claim check"):
        for c in report.claims:
            cites = " ".join(f"[{n}]" for n in c.cited) or "no citation"
            bad = f" · invalid citation {c.bad_citations}" if c.bad_citations else ""
            st.markdown(f"{VERDICT_ICONS.get(c.verdict, '')} **{c.verdict}** ({cites}{bad}): {c.text}")
            if c.reason:
                st.caption(c.reason)


def chat_history() -> list[Turn]:
    """Earlier turns, so follow-ups like "and why?" can be understood."""
    turns = []
    for msg in st.session_state.messages[:-1]:  # all but the message just sent
        text = msg["text"] if msg["role"] == "user" else msg["answer"].text
        turns.append(Turn(msg["role"], text))
    return turns


pipeline = get_pipeline()

# ---------------- Sidebar: documents + settings ----------------
with st.sidebar:
    st.header("📄 Documents")
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Index uploaded PDFs", disabled=not uploads, use_container_width=True):
        index_files(pipeline, save_uploads(uploads))
    if st.button("Use sample PDF", use_container_width=True):
        index_files(pipeline, [SAMPLE_PDF])

    store = pipeline.store
    if store and len(store):
        files = sorted({c.source for c in store.chunks})
        st.success(f"{len(store)} chunks from {len(files)} file(s)")
        st.caption(", ".join(files))
        if store.skipped_references:
            st.caption(f"{store.skipped_references} bibliography chunks left out of the index")
    else:
        st.info("No documents indexed yet.")

    st.header("⚙️ Retrieval")
    top_k = st.slider("Chunks per question (top-k)", 1, 10, pipeline.settings.top_k)
    default_weight = pipeline.settings.keyword_weight or KEYWORD_WEIGHT
    hybrid = st.toggle(
        "Hybrid search (meaning + keywords)",
        value=pipeline.settings.keyword_weight > 0,
        help="Ranks passages by embedding similarity AND by BM25 keyword matches, so exact "
        "names, numbers and rare terms count. Off = embeddings only.",
    )
    weight = (
        st.slider("Keyword (BM25) weight", 0.05, 0.5, default_weight, step=0.05,
                  help="0.15 measured best on the evals.")
        if hybrid else 0.0
    )

    st.header("🔎 Answers")
    check = st.toggle(
        "Check answers automatically",
        value=pipeline.settings.check_answers,
        help="After each answer, an LLM judge checks every claim against the cited passages "
        "(one extra LLM call per answer).",
    )
    pipeline.settings = dataclasses.replace(
        pipeline.settings, top_k=top_k, keyword_weight=weight, check_answers=check
    )
    st.caption(f"LLM: {pipeline.settings.llm_provider} / {pipeline.settings.llm_model}")

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []

# ---------------- Main area: chat ----------------
st.title("Chat with your PDFs")
st.caption(
    "Retrieval-Augmented Generation built from scratch: ask questions, follow up, or ask for a summary, "
    "in any language. Answers come only from your documents, with page citations."
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["text"])
        else:
            render_answer(msg["answer"])

ready = bool(pipeline.store and len(pipeline.store))
question = st.chat_input(
    "Ask a question, or ask for a summary" if ready else "Index a PDF first (see sidebar)",
    disabled=not ready,
)
if question:
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                answer = pipeline.ask(question, chat_history())
        except LLMError as e:
            st.error(str(e))
        else:
            render_answer(answer)
            st.session_state.messages.append({"role": "assistant", "answer": answer})
