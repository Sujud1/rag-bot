# PDF RAG Chatbot

Ask questions about your PDF files and get answers **grounded in the documents, with page citations**.
It's a Retrieval-Augmented Generation (RAG) pipeline built **from scratch in Python** (no LangChain or LlamaIndex), so every stage is visible, tested and explained in the code.

![Streamlit app answering a question about the sample PDF, with the cited source passage expanded](docs/screenshot.png)

## What it does

- **Ingests PDFs:** extracts text page by page, splits it into overlapping chunks and embeds them locally.
- **Answers questions:** finds the most relevant chunks and asks an LLM (Google Gemini) to answer **only from them**, citing sources as `[1]`, `[2]`.
- **Says "I don't know"** when the documents don't contain the answer, instead of making something up.
- **Two interfaces:** a terminal CLI (`ingest`, `ask`, `chat`) and a Streamlit web app with PDF upload.

## How RAG works here

```mermaid
flowchart LR
    subgraph INGEST["Ingest (once per set of PDFs)"]
        A[PDF files] --> B[Extract text<br/>per page]
        B --> C[Split into<br/>overlapping chunks]
        C --> D[Embed each chunk<br/>→ 384-dim vector]
        D --> E[(Vector index<br/>vectors + text + page)]
    end
    subgraph QUERY["Query (every question)"]
        Q[Question] --> QE[Embed question]
        QE --> S[Find top-k most<br/>similar chunks]
        E --> S
        S --> F{Similar<br/>enough?}
        F -- no --> N["Not found<br/>(LLM not called)"]
        F -- yes --> P[Prompt = rules +<br/>numbered sources + question]
        P --> L[LLM: Gemini]
        L --> ANS[Answer with<br/>page citations]
    end
```

The key idea: the LLM never reads the whole PDF. We **retrieve** the few passages most similar in meaning to the question, then **augment** the prompt with them, so the model **generates** an answer from evidence rather than from memory.

| Stage | File | What happens |
|---|---|---|
| 1. Load | [`rag/pdf_loader.py`](rag/pdf_loader.py) | `pypdf` extracts text per page. Unicode NFKC normalization turns math letters like `𝑛` into plain `n` so typed questions match. |
| 2. Chunk | [`rag/chunker.py`](rag/chunker.py) | Sliding window of 650 characters with 120 of overlap. It cuts at paragraph or sentence boundaries when possible and never crosses a page, so every chunk has one exact page number. |
| 3. Embed | [`rag/embedder.py`](rag/embedder.py) | The local `all-MiniLM-L6-v2` model turns text into unit-length vectors, where similar meaning gives similar direction. |
| 4. Store and search | [`rag/vector_store.py`](rag/vector_store.py) | A NumPy matrix of vectors. Search is one matrix-vector product (cosine similarity), with top-k found by `argpartition`. Saved as `.npy` + `.json`. |
| 5. Prompt | [`rag/prompts.py`](rag/prompts.py) | Numbered sources with file and page, plus strict rules: use only the sources, cite them, otherwise reply "not found". |
| 6. Generate | [`rag/llm/`](rag/llm/) | An abstract `LLMProvider` interface. The `GeminiProvider` retries rate limits and overloads with exponential backoff. |
| Glue | [`rag/pipeline.py`](rag/pipeline.py) | `RAGPipeline.ingest()` and `RAGPipeline.ask()`. The CLI and web app are thin layers over this class. |

## Design decisions (and the measurements behind them)

- **Built from scratch.** A framework would hide the interesting parts. Here the whole pipeline is about 800 lines of commented, tested Python.
- **Chunk size of 650, not 800 characters.** The embedding model reads at most 256 tokens and silently ignores the rest. Measuring the math-heavy sample showed 5 of 56 chunks exceeded that at 800 characters, and none do at 650. A test now guards this.
- **Two layers against hallucination:**
  1. **Similarity threshold (0.30).** On the sample, unrelated questions ("capital of France?") score at most 0.27 and real questions score at least 0.42. Below the threshold, the LLM is never called.
  2. **Grounded prompt.** It catches "gray zone" questions that pass the threshold. For example, the PDF *mentions* the "necklace problem" in a See-also list but never explains it, and the bot correctly answers "not found".
- **Retrieval is evaluated separately from generation.** [`evals/retrieval_questions.json`](evals/retrieval_questions.json) holds 10 hand-labelled questions, several paraphrased so they share no keywords with the answer. The result is **hit@4 = 100%** and **MRR = 0.95**. If the right chunk isn't retrieved, no LLM can fix it, so this half gets its own test.
- **Brute-force search instead of a vector database.** It's exact, has no extra dependencies, and is instant for thousands of chunks (O(n·d)). At millions of chunks you'd switch to an approximate index (FAISS or HNSW).
- **Provider abstraction (Strategy pattern).** The pipeline only knows `generate(system, prompt)`. Adding Claude or another LLM means one new class in `rag/llm/` plus one line in the factory.
- **Local embeddings, cloud LLM.** Indexing is free, works offline and needs no API key. Only question answering calls the API.

## Quick start

Requirements: Python 3.11+ (developed on 3.13) and a free [Gemini API key](https://aistudio.google.com/apikey).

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
# then edit .env and set GEMINI_API_KEY=...
```

### Command line

```bash
python cli.py ingest data/sample.pdf          # or a folder: python cli.py ingest data/
python cli.py ask "How can inclusion-exclusion count derangements?"
python cli.py chat                            # interactive; type 'exit' to quit
```

Example:

```text
$ python cli.py ask "What are the Bonferroni inequalities?"
According to the Bonferroni inequalities, the sum of the first terms in the
inclusion-exclusion formula is alternately an upper bound and a lower bound
for the left-hand side ... [1].

Sources:
  [1] sample.pdf, page 4 (similarity 0.44)
```

### Web app

```bash
streamlit run app.py
```

Open http://localhost:8501, then upload PDFs (or click **Use sample PDF**) and ask away. Click **Sources** under an answer to see the exact passages it was based on.

## Configuration

All settings are read from `.env` (see [`.env.example`](.env.example)):

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | (none) | Your key. `.env` is git-ignored, so it never reaches GitHub. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Any model your key can use. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `650` / `120` | Chunk length and overlap in characters. Re-run `ingest` after changing them. |
| `TOP_K` | `4` | Chunks given to the LLM per question. |
| `MIN_SCORE` | `0.30` | Minimum cosine similarity for a chunk to count as relevant. |

## Tests

```bash
python -m pytest                     # 56 tests, offline, no API calls (fake LLM)
RUN_LIVE=1 python -m pytest -k live  # optional: one real Gemini call
python -m rag.retrieval_eval         # retrieval report: hit@k and MRR per question
```

The tests cover chunking edge cases (including a loop-termination case), vector search against a brute-force reference, save/load round trips, retry and backoff logic, the whole pipeline, the CLI, and the Streamlit UI (via Streamlit's `AppTest`).

## Project structure

```text
rag-bot/
├── rag/
│   ├── pdf_loader.py      # PDF -> clean text per page
│   ├── chunker.py         # pages -> overlapping chunks
│   ├── embedder.py        # text -> unit vectors (sentence-transformers)
│   ├── vector_store.py    # NumPy vector index: add / search / save / load
│   ├── indexer.py         # PDFs -> VectorStore (the ingest path)
│   ├── prompts.py         # grounded system prompt + numbered sources
│   ├── pipeline.py        # RAGPipeline: ingest() and ask()
│   ├── retrieval_eval.py  # hit@k / MRR evaluation
│   ├── config.py          # settings from .env
│   └── llm/               # LLMProvider interface + Gemini implementation
├── cli.py                 # terminal interface
├── app.py                 # Streamlit web interface
├── evals/                 # labelled retrieval questions
├── tests/                 # pytest suite
└── data/sample.pdf        # sample document (see Credits)
```

## Limitations

- **Formulas lose their layout.** Plain-text extraction flattens stacked notation such as sums with limits, and superscripts like (−1)ⁿ⁺¹. Questions about *ideas* work well, but questions that depend on reading an exact formula are weaker. A layout-aware or LaTeX-aware extractor would help.
- **No OCR.** Scanned PDFs contain images, not text. They are detected and reported, but not read.
- **English-focused embeddings.** `all-MiniLM-L6-v2` is trained mainly on English. For other languages (for example Hebrew), swap in a multilingual model such as `paraphrase-multilingual-MiniLM-L12-v2`.
- **No conversation memory.** Each question is answered on its own, so follow-ups like "and why is that?" don't know the previous turn.
- **Chunks never cross page boundaries.** This keeps citations exact, but a sentence that continues onto the next page gets split.
- **Free-tier rate limits.** Gemini's free tier limits requests per minute. The app retries with backoff and then shows a clear error.
- **Web uploads live only for the browser session.** They are indexed in memory and don't replace the CLI's saved index.

## Future work

- A `ClaudeProvider` (the interface is ready for it), plus a provider switch in the UI
- Hybrid search (BM25 keywords + embeddings) and a cross-encoder reranker
- Conversation memory via question rewriting ("and why?" becomes a standalone question)
- An answer-quality evaluation (faithfulness to the cited sources), alongside the retrieval evaluation

## Credits

- **Sample document:** [`data/sample.pdf`](data/sample.pdf) is the Wikipedia article ["Inclusion–exclusion principle"](https://en.wikipedia.org/w/index.php?title=Inclusion%E2%80%93exclusion_principle&oldid=1382313055) (revision 1382313055), by Wikipedia contributors, saved as a PDF without modification. It is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and the article also incorporates material from PlanetMath under CC BY-SA. The MIT license below does **not** apply to this file.
- **Embedding model:** [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache 2.0).
- **LLM:** Google Gemini via the [`google-genai`](https://pypi.org/project/google-genai/) SDK.

## License

The code is released under the [MIT License](LICENSE). The sample PDF is under CC BY-SA 4.0, as described above.
