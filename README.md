# PDF RAG Chatbot

[![tests](https://github.com/Sujud1/rag-bot/actions/workflows/tests.yml/badge.svg)](https://github.com/Sujud1/rag-bot/actions/workflows/tests.yml)
[![coverage](https://raw.githubusercontent.com/Sujud1/rag-bot/badges/coverage.svg)](https://github.com/Sujud1/rag-bot/actions/workflows/tests.yml)

Chat with your PDF files: ask questions, ask follow-ups, or ask for a summary, in any language. You get answers **grounded in the documents, with page citations**.
It's a Retrieval-Augmented Generation (RAG) pipeline built **from scratch in Python** (no LangChain or LlamaIndex), so every stage is visible, tested and explained in the code.

![Streamlit app: a cited answer about the sample PDF, followed by the automatic answer check, which lists each claim with its verdict](docs/screenshot.png)

## What it does

- **Ingests PDFs:** extracts text page by page, splits it into overlapping chunks and embeds them locally.
- **Answers questions** from the most relevant passages, citing them as `[1]`, `[2]`. When the passages only partly answer a question, it says which part is missing.
- **Summarizes whole documents** ("summarize", "what is this file about?", "explain the paper") with map-reduce over *all* chunks, cited by page as `[p. 3]`.
- **Holds a conversation.** Follow-ups like "and why did that happen?" are understood from the chat history, and greetings get a friendly reply.
- **Answers in your language.** Ask in Hebrew about an English paper and you get a Hebrew answer, still cited from the English source.
- **Says "I couldn't find that"** instead of making things up, including for general-knowledge questions the documents don't cover.
- **Checks its own answers (optional).** Each claim is compared with the passage it cites and labelled supported, partial or unsupported.
- **Hybrid search.** Embeddings for meaning plus BM25 for exact words, with bibliography pages filtered out, all measured with hit@k and MRR evals.
- **Two LLM providers:** Gemini (free tier) or Claude, switched with one setting.
- **Two interfaces:** a terminal CLI (with `search` and `inspect` debugging commands) and a Streamlit web app with PDF upload.

## How RAG works here

```mermaid
flowchart LR
    subgraph INGEST["Ingest (once per set of PDFs)"]
        A[PDF files] --> B[Extract text<br/>per page]
        B --> C[Split into<br/>overlapping chunks]
        C --> X[Drop bibliography<br/>chunks]
        X --> D[Embed each chunk<br/>→ 384-dim vector]
        D --> E[(Vector + BM25 index<br/>+ calibrated threshold)]
    end
    subgraph QUERY["Every message"]
        M[Message +<br/>chat history] --> R{Router<br/>LLM call}
        R -- greeting --> G[Friendly reply]
        R -- summary --> SM[Summarize groups of chunks,<br/>then combine → cited by page]
        R -- question --> RW[Standalone query<br/>in the documents' language]
        RW --> S[Hybrid search with rewrite + original,<br/>merge round-robin → top-k]
        E --> S
        S --> F{Beats the<br/>threshold?}
        F -- no --> N["Not found<br/>(no answer call)"]
        F -- yes --> P[Grounded prompt:<br/>numbered sources + question]
        P --> L[LLM: Gemini or Claude]
        L --> ANS[Answer in the user's<br/>language, with citations]
        ANS -.-> CK[Optional check:<br/>judge each claim vs. its source]
    end
```

The key idea: the LLM never reads the whole PDF to answer a question. We **retrieve** the few passages most similar in meaning, then **augment** the prompt with them, so the model **generates** an answer from evidence rather than from memory. Two kinds of request can't work that way, so they take a different path. Greetings have nothing to search for, and whole-document summaries need *every* chunk, not the top 4.

| Stage | File | What happens |
|---|---|---|
| 1. Load | [`rag/pdf_loader.py`](rag/pdf_loader.py) | `pypdf` extracts text per page. Unicode NFKC normalization turns math letters like `𝑛` into plain `n` so typed questions match. |
| 2. Chunk | [`rag/chunker.py`](rag/chunker.py) | Sliding window of 650 characters with 120 of overlap. It cuts at paragraph or sentence boundaries when possible and never crosses a page, so every chunk has one exact page number. |
| 2b. Filter | [`rag/references.py`](rag/references.py) | Drops bibliography blocks, which repeat every topic word but answer nothing. They're recognised by their density of citation signals: years in brackets, "et al.", ISBN, numbered entries. |
| 3. Embed | [`rag/embedder.py`](rag/embedder.py) | The local `all-MiniLM-L6-v2` model turns text into unit-length vectors, where similar meaning gives similar direction. |
| 4. Store and search | [`rag/vector_store.py`](rag/vector_store.py), [`rag/bm25.py`](rag/bm25.py) | **Hybrid search.** A NumPy matrix of vectors (cosine similarity is one matrix-vector product) plus a from-scratch BM25 keyword index. Each query ranks the chunks two ways, by meaning and by meaning + exact words, and all rankings merge round-robin. |
| 5. Calibrate | [`rag/calibration.py`](rag/calibration.py) | At ingest time, measures this index's "noise floor" (how similar 20 unrelated questions look) and sets the relevance threshold just above it. |
| 6. Route | [`rag/conversation.py`](rag/conversation.py) | One LLM call returns JSON: intent (chat, summary or question), the user's language, and a standalone search query. Keyword rules take over if that call fails. |
| 7. Prompt | [`rag/prompts.py`](rag/prompts.py) | Numbered sources with file and page. Rules: answer from the sources, cite them, say which part is missing, never add outside facts. |
| 8. Summarize | [`rag/summarizer.py`](rag/summarizer.py) | Map step: summarize groups of about 12k characters in reading order, keeping `[p. N]` citations. Reduce step: combine them in the user's language. |
| 9. Generate | [`rag/llm/`](rag/llm/) | An abstract `LLMProvider` interface with two implementations. `GeminiProvider` retries rate limits and overloads with its own exponential backoff. `ClaudeProvider` leaves retries to the Anthropic SDK and handles refusals with a server-side fallback model. |
| 10. Check (optional) | [`rag/faithfulness.py`](rag/faithfulness.py) | Splits the answer into claims with their citations, flags citations to sources that don't exist, then one LLM-judge call labels each claim *supported*, *partial* or *unsupported* against its cited passages. |
| Glue | [`rag/pipeline.py`](rag/pipeline.py) | `RAGPipeline.ingest()` and `RAGPipeline.ask(message, history)`. The CLI and web app are thin layers over this class. |

## Debugging a real paper: what went wrong and what fixed it

On a real research paper (Bastani et al., PNAS 2025, 8 two-column pages, 112 chunks), the first version answered "couldn't find" to *"What method does the paper propose?"*, *"What are the main results?"* and *"explain the file"*. I debugged it step by step, measuring at each stage:

1. **Text extraction was fine.** `python cli.py inspect paper.pdf --page 1` showed the two columns and the abstract in the right order. Extraction was not the problem.
2. **Retrieval was the problem.** `python cli.py search "What are the main results?"` showed top scores of **0.28–0.34**, all on the wrong pages. The abstract, which answers the question, wasn't in the top 4. A vague question ("the main results") doesn't resemble any specific passage, so it scores near the noise floor of unrelated questions (0.27).
3. **Three things then turned weak matches into "not found":**
   - a fixed threshold of 0.30, tuned on a different document, cut the best match;
   - an over-strict prompt ("answer only if the sources fully answer") rejected partly relevant passages;
   - "explain the file" can't be answered by *any* 4 chunks, because it's about the whole document.

The fixes, each checked with the evals:

| Change | Effect (paper eval, 12 questions) |
|---|---|
| Router rewrites vague questions using the document's opening text | Weakest real question went from 0.30 to above 0.54. The method and results questions now retrieve the abstract (about 0.75). |
| Search with the rewrite **and** the original, merged round-robin | hit@4 **100%** on both documents (MRR 0.82 on the paper, 0.85 on the sample) |
| Threshold calibrated per index instead of a fixed 0.30 | Holds for any embedding model (see below) |
| Prompt allows partial answers and states what's missing | Partly covered questions get useful, cited answers |
| Summary intent with map-reduce | "Explain the file" gives a structured, page-cited summary |

**Re-checked live after all the changes** (`python cli.py ask ...` on the paper, with a calibrated threshold of 0.255). Every question is answered from the right pages:

| Question | Before | Now: pages cited (similarity) |
|---|---|---|
| What method does the paper propose? | "couldn't find" | p. 2 (0.68), p. 2 (0.43) |
| What are the main results? | "couldn't find" | p. 1 (0.75) |
| How many students took part in the experiment? | answered | p. 2 (0.46): "nearly 1,000 students" |
| What happened to exam performance once the AI was taken away? | answered | p. 4 (0.65), p. 1 (0.62) |
| What are the limitations of the study? | answered | p. 7 (0.68), p. 7 (0.41) |

How the merging strategy was chosen (all measured with `python -m rag.retrieval_eval --rewrite`):

| Merge strategy | Paper hit@4 | Sample hit@4 | Problem |
|---|---|---|---|
| Rewrite only | 100% | 90% | Topic words added to *precise* questions pull in generic pages |
| Max score over both queries | 92% | 90% | Rewrites score higher everywhere and drown out precise matches |
| Reciprocal Rank Fusion | 100% | 100% | Rewards agreement, so it failed live when the original query was vague |
| **Round-robin (used)** | **100%** | **100%** | Each phrasing keeps its own best matches |

### Better search: hybrid keywords + embeddings, minus the bibliography

Embeddings match *meaning* but are fuzzy about exact words, so names, numbers and rare terms like "GPT Tutor", "Bonferroni" or "1,000" can get lost. [BM25](rag/bm25.py), the classic search-engine formula (written from scratch here), rewards exactly those. And a paper's reference list repeats every topic word, so it kept taking top-4 slots while answering nothing.

| Setup | Paper MRR / hit@1 (raw · rewritten) | Sample MRR / hit@1 (raw · rewritten) |
|---|---|---|
| Embeddings only, references kept | 0.73 / 50% · 0.79 / 67% | 0.95 / 90% · 0.80 / 60% |
| Hybrid ranking only (cosine + 0.15 × BM25) | 0.80 / 67% · – | 0.95 / 90% · – |
| **Hybrid + plain ranking interleaved, references skipped (used)** | **0.82 / 67% · 0.86 / 75%** | **0.95 / 90% · 0.83 / 70%** |
| Cross-encoder reranker over the top 20 | 0.82 / 75% (hit@4 **92%**) · – | 0.93 / 90% · – |

hit@4 stays at 100% in the chosen setup. Four lessons came out of it:

- **Keep the plain ranking next to the hybrid one.** With hybrid ranking alone, the vague *"What method does the paper propose?"* lost its best passage to chunks that merely contain "method" and "paper", and fell below the relevance threshold. Each query now contributes both rankings to the round-robin, so its best semantic match is never pushed out.
- **The BM25 weight matters less than that.** 0.1–0.15 was best on raw questions. Hybrid ranking alone lost hit@4 from 0.2 upwards, but the interleaved version gives the same results from 0.15 to 0.3.
- **The reranker wasn't adopted.** `ms-marco-MiniLM` raised hit@1 but dropped *"What is the difference between GPT Base and GPT Tutor?"* entirely. It preferred passages comparing the tools' *effects* over the ones *defining* them, and it would add a 90 MB model.
- **Bibliography detection** counts citation signals per chunk. Normal text measured 0–3 and bibliographies 4–19. Only blocks of them are dropped, and the first chunk of a block is kept because it still holds the end of the real text (10 of 112 chunks dropped in the paper, 6 of 69 in the sample).

The rewritten-question numbers move a few points between runs, because the router's rewrites vary. A near-identical earlier run gave 0.76 for the paper and 0.93 for the sample. The raw-question numbers are deterministic.

### Checking answers automatically

Retrieval evals show whether the right passages were *found*. [`rag/faithfulness.py`](rag/faithfulness.py) checks the other half: whether the answer then says **only what those passages support**. It works in two layers:

1. **Free, deterministic checks.** The answer is split into claims (sentences and bullet points), each with its citations. A citation to a source that doesn't exist (`[7]` when 4 were shown) is flagged with no LLM involved.
2. **An LLM judge.** One extra call sees the numbered sources and the numbered claims, and labels each claim *supported*, *partial*, *unsupported* or *no_claim* (for example, "the documents don't cover X"). Judging one short claim at a time against its cited passage is much more reliable than asking "is this answer good?".

Turn it on with the sidebar toggle, `python cli.py ask "..." --check`, or `CHECK_ANSWERS=true`. Live results from `python -m rag.answer_eval` (Gemini answering and judging, all 22 questions):

| Document | Answered | Faithfulness | Fully faithful answers | Claims with a citation |
|---|---|---|---|---|
| Paper (12 questions) | 12/12 | 96–98% | 11/12 | 85–90% |
| Sample (10 questions) | 10/10 | 99% | 9/10 | 78% |

The ranges come from two runs. The checker found two real kinds of problem:

- **False "not covered" claims.** *"The provided sources do not mention where the data or replication materials are"* was flagged because source 2 names the GitHub repository. So the judge catches wrong statements about what's *missing*, not only invented facts.
- **Uncited claims.** A formula line cited nothing and was cut off mid-formula, and it was judged *partial*. About 1 claim in 5 lacks a citation. Those claims are judged against all the sources shown, so they're still checked, but a reader can't see where they came from.

Running this eval also exposed **two bugs in the Gemini provider**:
- There was no request timeout, so one stalled connection froze the whole run.
- The SDK's own retry loop (5 attempts, up to 60 s apart) ran inside ours, which could turn one bad request into about 40 minutes.

Now there is a 60-second timeout, the SDK's retries are off, and our backoff loop is the only one. The eval also pauses between questions to stay under the free tier's 15 requests per minute.

## Design decisions (and the measurements behind them)

- **Built from scratch.** A framework would hide the interesting parts. Here the whole pipeline is about 1,350 lines of commented, tested Python.
- **Chunk size of 650, not 800 characters.** The embedding model reads at most 256 tokens and silently ignores the rest. At 800 characters, 5 of 56 chunks of the math-heavy sample were over that limit, and none are at 650. A test guards this.
- **Relevance threshold calibrated per index.** Cosine scores aren't absolute. They depend on the model and the document. Comparing two embedding models on raw questions:

  | Model | Sample hit@4 / MRR | Paper hit@4 / MRR | Unrelated questions score up to | Real questions score at least |
  |---|---|---|---|---|
  | **all-MiniLM-L6-v2 (used)** | 100% / 0.95 | 100% / 0.73 | 0.27 | 0.30 (0.54 after rewriting) |
  | bge-small-en-v1.5 | 100% / 0.93 | 92% / 0.72 | **0.62** | 0.61 |

  With bge, a fixed 0.30 would let *everything* through, and its on-topic and off-topic score ranges overlap. Calibrating per index makes the threshold correct for whatever model and document you use. It also showed that bge isn't better here, so MiniLM stays.
- **Two layers against hallucination:**
  1. **Threshold.** Below it, the answer step never runs.
  2. **Grounded prompt.** It handles "gray zone" questions. For example, the sample PDF *names* the "necklace problem" in a See-also list but never explains it, and the bot correctly says it can't find an explanation.
- **Questions are translated for search, not the index.** The router writes the search query in the documents' language, so an English index answers Hebrew questions without a 470 MB multilingual model.
- **Retrieval is evaluated separately from generation.** If the right chunk isn't retrieved, no LLM can fix it. [`evals/`](evals/) holds labelled questions for both documents.
- **Brute-force search instead of a vector database.** It's exact, has no extra dependencies, and is instant for thousands of chunks (O(n·d)). At millions of chunks you'd switch to FAISS or HNSW.
- **Provider abstraction (Strategy pattern).** The pipeline only knows `generate(system, prompt, json_mode)`. Claude was added as one new class ([`rag/llm/claude.py`](rag/llm/claude.py)) plus one branch in the factory, and no other file changed. Switch with `LLM_PROVIDER=claude`.

## Quick start

Requirements: Python 3.11+ (developed on 3.13), plus either a free [Gemini API key](https://aistudio.google.com/apikey) or Claude access (run `ant auth login`, or use an API key from [platform.claude.com](https://platform.claude.com)).

```bash
git clone https://github.com/Sujud1/rag-bot.git
cd rag-bot
python -m venv .venv
```

Activate the environment:

```bash
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

Install and configure:

```bash
pip install -r requirements.txt      # a few minutes: includes PyTorch
cp .env.example .env                 # Windows: copy .env.example .env
# then edit .env: set GEMINI_API_KEY=...
# or, for Claude: LLM_PROVIDER=claude, then `ant auth login` (or set ANTHROPIC_API_KEY)
```

### Command line

```bash
python cli.py ingest data/sample.pdf          # or a folder: python cli.py ingest data/
python cli.py ask "How can inclusion-exclusion count derangements?"
python cli.py chat                            # conversation with memory; 'exit' to quit
python cli.py ask "How many students took part?" --check   # also verify every claim
```

A real session (answers shortened):

```text
You: What is a derangement?
Bot: In combinatorics and set theory, a derangement of a set $A$ is defined as a
     bijection from the set $A$ into itself that has no fixed points [1].
Sources:
  [1] sample.pdf, page 6 (similarity 0.71)

You: and how many are there?
Bot: For a finite set of cardinality $n$, the number of derangements is given by
     the formula $[n! / e]$, where $[x]$ denotes the nearest integer to $x$ [1][3].

You: summarize the document
Bot: This document provides an overview of the inclusion–exclusion principle (PIE),
     outlining its mathematical formulas, generalizations, and applications in
     combinatorics, probability, and number theory.
     * Applications: Counting derangements, surjective functions, and permutations
       with forbidden positions [p. 3, 6, 7]. ...
     * Attribution & History: Originally attributed to Abraham de Moivre (1718), with
       subsequent contributions by Daniel da Silva (1854) and J. J. Sylvester (1883) [p. 1].
(Summary of the whole document; pages cited: 1, 2, 3, 4, 6, 7, 8, 9)
```

Debugging tools, which need no API key:

```bash
python cli.py search "What are the main results?"   # top-k chunks, scores and the threshold
python cli.py inspect data/sample.pdf --page 1      # the text extracted from a page
```

### Web app

```bash
streamlit run app.py
```

Open http://localhost:8501, then upload PDFs (or click **Use sample PDF**) and chat. Click **Sources** under an answer to see the exact passages it was based on. Switch on **Check answers automatically** in the sidebar to have every claim verified.

Follow-up questions are understood from the conversation:

![A question, then the follow-up "and how many are there?", answered with citations](docs/screenshot-conversation.png)

## Configuration

All settings are read from `.env` (see [`.env.example`](.env.example)):

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini` or `claude`. |
| `GEMINI_API_KEY` | (none) | Your key. `.env` is git-ignored, so it never reaches GitHub. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Any model your key can use. |
| `ANTHROPIC_API_KEY` | (none) | Optional: `ant auth login` works without a key. |
| `CLAUDE_MODEL` | `claude-opus-5-5` | Any Claude model ID. |
| `CLAUDE_EFFORT` | `medium` | How hard Claude thinks: `low`, `medium` or `high`. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model. Re-run `ingest` after changing it. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `650` / `120` | Chunk length and overlap in characters. Re-run `ingest` after changing them. |
| `TOP_K` | `4` | Chunks given to the LLM per question. |
| `KEYWORD_WEIGHT` | `0.15` | Weight of BM25 keyword matching in hybrid search. `0` = embeddings only. |
| `CHECK_ANSWERS` | `false` | Check every answer's claims against its sources (one extra LLM call). Also a sidebar toggle in the web app and `--check` in the CLI. |
| `SKIP_REFERENCES` | `true` | Leave bibliography chunks out of the index. Re-run `ingest` after changing it. |
| `MIN_SCORE` | `auto` | Relevance threshold. `auto` calibrates it per index; a number overrides it. |

## Tests and evaluation

```bash
python -m pytest                          # 164 tests, offline, no API calls (fake LLM)
RUN_LIVE=1 python -m pytest -k live       # optional: one real call to the configured provider
python -m rag.retrieval_eval              # hit@k, MRR, scores vs. threshold, per question
python -m rag.retrieval_eval --rewrite    # same, with questions rewritten by the LLM router
python -m rag.answer_eval                 # end to end: answer every question, then check each claim
```

The tests cover chunking edge cases, vector search against a brute-force reference, round-robin merging, threshold calibration, router parsing and its keyword fallback, map-reduce summaries, citation parsing, claim splitting and the answer judge, BM25 against a hand-computed score, reference detection, the pipeline, the CLI, and the Streamlit UI (via Streamlit's `AppTest`).

### Evaluation results

**Retrieval** (`python -m rag.retrieval_eval`, k = 4). *hit@k* is the share of questions where a chunk from a correct page is among the top k. *MRR* (mean reciprocal rank) is the average of 1/rank of the first correct chunk, so 1.0 means always first.

| Document | Questions | Query | hit@1 | hit@4 | MRR |
|---|---|---|---|---|---|
| Sample (Wikipedia, 10 pages) | 10 | as written | 90% | 100% | 0.95 |
| Sample | 10 | rewritten by the router (`--rewrite`) | 70% | 100% | 0.83 |
| Paper (PNAS, 8 pages) | 12 | as written | 67% | 100% | 0.82 |
| Paper | 12 | rewritten by the router | 75% | 100% | 0.86 |

**Answers** (`python -m rag.answer_eval`, an LLM judge checking each claim against its cited passages; see [Checking answers automatically](#checking-answers-automatically)):

| Document | Answered | Faithfulness | Fully faithful | Claims with a citation |
|---|---|---|---|---|
| Sample | 10/10 | 99% | 9/10 | 78% |
| Paper | 12/12 | 96–98% | 11/12 | 85–90% |

Every eval question also scores above its index's calibrated relevance threshold (pass@threshold 100%), and the 20 unrelated calibration questions all score below it.

**Continuous integration.** [`.github/workflows/tests.yml`](.github/workflows/tests.yml) runs the whole suite on every push and pull request, using CPU-only PyTorch, a cached embedding model and Python 3.13. CI needs **no API key**, because every LLM call in the tests goes to a fake LLM (`tests/conftest.py`). On `main`, the workflow measures coverage with `pytest-cov`, turns it into an SVG with `genbadge` and publishes it to the `badges` branch, which the coverage badge above reads. No third-party coverage service is involved. To measure coverage locally:

```bash
pip install pytest-cov
python -m pytest --cov=rag --cov=cli --cov=app      # about 88%
```

The paper's eval ([`evals/bastani_questions.json`](evals/bastani_questions.json)) runs only if you add the paper yourself, because its license doesn't allow redistribution here. Download it from [doi.org/10.1073/pnas.2422633122](https://doi.org/10.1073/pnas.2422633122) and save it as `data/bastani-2025.pdf`.

## Project structure

```text
rag-bot/
├── rag/
│   ├── pdf_loader.py      # PDF -> clean text per page
│   ├── chunker.py         # pages -> overlapping chunks
│   ├── embedder.py        # text -> unit vectors (sentence-transformers)
│   ├── references.py      # drop bibliography chunks at ingest
│   ├── bm25.py            # keyword search (BM25), from scratch
│   ├── vector_store.py    # hybrid search (vectors + BM25), multi-query merging, save/load
│   ├── calibration.py     # per-index relevance threshold
│   ├── indexer.py         # PDFs -> VectorStore (the ingest path)
│   ├── conversation.py    # router: intent, language, standalone query
│   ├── prompts.py         # grounded system prompt + numbered sources
│   ├── summarizer.py      # map-reduce document summaries
│   ├── pipeline.py        # RAGPipeline: ingest() and ask()
│   ├── faithfulness.py    # automatic answer check: claims vs. cited sources
│   ├── retrieval_eval.py  # hit@k / MRR / threshold evaluation
│   ├── answer_eval.py     # end-to-end answer faithfulness evaluation
│   ├── config.py          # settings from .env
│   └── llm/               # LLMProvider interface + Gemini and Claude implementations
├── cli.py                 # terminal interface
├── app.py                 # Streamlit web interface
├── evals/                 # labelled retrieval questions per document
├── tests/                 # pytest suite
└── data/sample.pdf        # sample document (see Credits)
```

## Limitations

- **Formulas lose their layout.** Plain-text extraction flattens stacked notation such as sums with limits, and superscripts like (−1)ⁿ⁺¹. Questions about *ideas* work well, but questions that depend on reading an exact formula are weaker.
- **No OCR.** Scanned PDFs contain images, not text. They are detected and reported, but not read.
- **Reference skipping is a heuristic.** It's tuned on two documents: normal text had 0–3 citation signals per chunk, bibliographies 4–19. Its side effects: you can't ask about a specific reference, and an unusual citation style may slip through. Turn it off with `SKIP_REFERENCES=false`.
- **Each message costs one extra LLM call** for routing, and a summary costs one call per ~12k characters plus one more. On Gemini's free tier, long sessions can hit the per-minute rate limit. The app retries with backoff and then shows a clear error.
- **The answer check is an LLM judging an LLM.** Here it's even the same model, so it can share the answerer's blind spots. Treat its score as a smoke alarm, not a proof. Each check costs one extra call, so it's off by default.
- **The router is an LLM.** Its rewrites vary slightly between runs, so `--rewrite` eval numbers move by a few points. The offline tests use the original questions and are deterministic.
- **English-focused embeddings.** Questions in other languages work, because they're translated for search, but *documents* in other languages need a multilingual `EMBEDDING_MODEL`.
- **Chunks never cross page boundaries.** This keeps citations exact, but a sentence that continues onto the next page gets split.
- **Web uploads live only for the browser session.** They are indexed in memory and don't replace the CLI's saved index.

## Future work

- A provider switch in the UI (today it's chosen in `.env`)
- A reranker that keeps the passages *defining* a concept (the one I tried lost them; see above)
- Check summaries too (today only question answers are checked), and use a second, different model as the judge

## Credits

- **Sample document:** [`data/sample.pdf`](data/sample.pdf) is the Wikipedia article ["Inclusion–exclusion principle"](https://en.wikipedia.org/w/index.php?title=Inclusion%E2%80%93exclusion_principle&oldid=1382313055) (revision 1382313055), by Wikipedia contributors, saved as a PDF without modification. It is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and the article also incorporates material from PlanetMath under CC BY-SA. The MIT license below does **not** apply to this file.
- **Evaluation paper (not included):** H. Bastani, O. Bastani, A. Sungu, H. Ge, Ö. Kabakcı, R. Mariman, "Generative AI without guardrails can harm learning: Evidence from high school mathematics," *PNAS* 122 (2025) e2422633122, CC BY-NC-ND 4.0.
- **Embedding model:** [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache 2.0).
- **LLMs:** Google Gemini via the [`google-genai`](https://pypi.org/project/google-genai/) SDK, and Anthropic Claude via the [`anthropic`](https://pypi.org/project/anthropic/) SDK.

## License

The code is released under the [MIT License](LICENSE). The sample PDF is under CC BY-SA 4.0, as described above.
