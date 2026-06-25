# simple RAG x2

A small, self-contained **RAG** (Retrieval-Augmented Generation) project written in Python. It lets you ask questions about a plain-text document and get answers grounded in that document — using **local AI models** via [Ollama](https://ollama.com), with no cloud API keys required.

**simple RAG x2** is an upgraded fork of the original *simple RAG start* project. It adds a second sample document (`input10.txt`), improved retrieval for structured technical text, and a stronger local LLM. See [What's new in this version](#whats-new-in-this-version) for the full list of additions.

For terminology, see [Key concepts](#key-concepts). For where embeddings run, see [About `nomic-embed-text`](#about-nomic-embed-text).

---

## What's new in this version

This section lists everything added or changed in **simple RAG x2** compared to the original simple RAG.

### Documents and UI

| Addition | Details |
|----------|---------|
| **`input10.txt`** | Second knowledge base: ~80 KB sample with **10 numbered sections** and sub-sections. Good for testing retrieval across a larger, multi-topic document. |
| **Document selector** | Streamlit dropdown to switch between `input.txt` and `input10.txt`; each selection re-indexes that file. |
| **Document description** | UI shows a short summary of the selected sample file. |
| **`input10.txt` as default** | The app opens with the larger sample document selected first. |

### Retrieval (the main fix for `input10.txt`)

The original RAG split text into fixed 500-character blocks after collapsing all whitespace. That destroyed section structure and made cross-topic search unreliable. **x2 replaces that with:**

| Addition | Details |
|----------|---------|
| **Section-aware chunking** | Parses numbered headings (`6.3.2 Pre-conditions`, `6.7.6 Requirements`, …) and groups content under each section. |
| **Section headers in chunks** | Every chunk is prefixed with `[Section 6.3.2 — Pre-conditions]` so embeddings and the LLM know which part of the document it belongs to. |
| **Hybrid retrieval** | Combines **semantic search** (cosine similarity on embeddings) with **keyword matching** (section numbers, reference IDs, and query terms). |
| **Reciprocal rank fusion (RRF)** | Merges semantic and keyword rankings instead of relying on embeddings alone. |
| **Section boosting** | When your question mentions a section number (e.g. `6.7`), chunks from `6.7.x` get a relevance boost. |
| **Larger chunks** | 1200 characters per chunk (was 500), 150-character overlap (was 100). |
| **Higher default `top_k`** | 6 context chunks sent to the LLM (was 3); UI slider range 1–10 (was 1–5). |
| **Retrieval transparency** | UI shows **section ID**, **fused score**, **semantic score**, and **keyword score** for each retrieved chunk. |

### Performance and caching

| Addition | Details |
|----------|---------|
| **Batched embeddings** | Embeds up to 16 chunks per Ollama call (was one at a time). |
| **Disk cache** (`.rag_cache/`) | Saves embeddings after first index; subsequent app starts load from cache in seconds. |
| **`.gitignore`** | Excludes `.rag_cache/`, `.venv/`, caches, and local secrets from git. |

### Models and prompts

| Addition | Details |
|----------|---------|
| **`gpt-oss:latest`** | Replaces `llama3.2` as the answer LLM. |
| **Context-grounded system prompt** | Instructs the model to cite section labels from the retrieved context. |
| **`search()` API** | New method on `SimpleRAG` to run retrieval only (without calling the LLM), useful for debugging. |

### What stayed the same

- Still a single `rag.py` + `app.py` layout — no vector database, no cloud APIs.
- Embeddings still use local **`nomic-embed-text`** via Ollama.
- `input.txt` (shorter sample) still works; section-aware chunking applies when numbered headings are present.

---

## What does this project do?

Given a text document, you can ask questions such as:

- *"What are the pre-conditions?"* (with `input.txt`)
- *"What are the pre-conditions for section 6.3?"* (with `input10.txt`)

A plain chatbot only knows what it was trained on. It has **not** read your document. **RAG fixes this** by:

1. **Reading** your document
2. **Finding** the most relevant passages for your question
3. **Sending** those passages to a language model along with your question
4. **Generating** an answer based on your document — not on guesswork

The app ships with two sample `.txt` files: a **short excerpt** (`input.txt`) and a **longer multi-section document** (`input10.txt`). Pick either one from the **Source document** dropdown, or replace them with your own text.

```
┌──────────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐
│  input.txt or    │ ──▶ │ Split into   │ ──▶ │  Embeddings │ ──▶ │ Vector store │
│  input10.txt     │     │   sections   │     │  (local)    │     │ RAM + cache  │
└──────────────────┘     └──────────────┘     └─────────────┘     └──────────────┘
                                                                      │
Your question ──▶ embed question ──▶ hybrid search ◀──────────────────┘
                                              │
                                              ▼
                                    ┌──────────────────┐
                                    │ gpt-oss:latest   │
                                    │ generates answer │
                                    └──────────────────┘
```

---

## Key concepts

| Term | Description |
|------|-------------|
| **LLM** | Large language model — reads context and writes answers. Here: `gpt-oss:latest`. |
| **RAG** | Retrieval-Augmented Generation. Retrieves relevant text first, then generates an answer from that text. |
| **Embedding** | A vector representing the meaning of a piece of text. Similar meanings → similar vectors. |
| **Chunk** | A searchable piece of a document. Long documents are split into chunks before embedding. |
| **Ollama** | Runs AI models locally. Both the embedding model and the LLM are invoked through Ollama on your machine. |
| **nomic-embed-text** | Embedding model used for semantic search. See [below](#about-nomic-embed-text). |
| **Hybrid retrieval** | Combines semantic embeddings with keyword matching for section numbers and terms. |
| **top-k** | How many chunks are sent to the LLM. Default: 6. |

---

## About `nomic-embed-text`

**Where it comes from**

`nomic-embed-text` is an open embedding model published by [Nomic AI](https://www.nomic.ai/). It is distributed through the [Ollama model library](https://ollama.com/library/nomic-embed-text). You install it once on your machine with:

```bash
ollama pull nomic-embed-text
```

**Where it runs**

All embedding work happens **locally** through the Ollama daemon on your computer (default API: `http://127.0.0.1:11434`). The Python app does not embed text itself — it sends chunk text and your question to Ollama via `ollama.embed()`, and Ollama loads and runs `nomic-embed-text` on your CPU or GPU.

**What it is used for**

| Step | When | What gets embedded |
|------|------|--------------------|
| **Indexing** | App startup (first time per document) | Every document chunk |
| **Querying** | Each question you ask | Your question |

The LLM (`gpt-oss:latest`) is a separate model used only to **write the final answer**. `nomic-embed-text` never generates prose — it only produces vectors for similarity search.

---

## What you need before starting

### 1. Python 3.10 or newer

```bash
python3 --version
```

### 2. Ollama

Install from [https://ollama.com](https://ollama.com), then verify Ollama is running:

```bash
ollama --version
ollama list
```

### 3. Two local models

| Model | Role |
|-------|------|
| `gpt-oss:latest` | Writes answers |
| `nomic-embed-text` | Creates search vectors (embeddings) |

```bash
ollama pull gpt-oss:latest
ollama pull nomic-embed-text
```

---

## Installation

```bash
cd "/path/to/simple RAG x2"
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Dependencies: **streamlit** (UI), **ollama** (Python client for the local Ollama API), **numpy** (similarity math).

---

## Running the app

```bash
source .venv/bin/activate
streamlit run app.py
```

Open `http://localhost:8501` if the browser does not launch automatically.

### Using the UI

1. Choose **Source document** (`input.txt` or `input10.txt`)
2. Wait for *"Indexed N sections from …"*
3. Type a question and click **Ask**
4. Review the **Answer** and **Retrieved context** (with per-chunk scores)

---

## Sample documents

| File | Size | Best for |
|------|------|----------|
| **`input.txt`** | ~5 KB | Quick demos — one focused topic with numbered sub-sections |
| **`input10.txt`** | ~80 KB | Multi-section documents — 10 top-level sections with headings and sub-sections |

Both files are plain `.txt` included as examples. Replace their contents or add new files via `AVAILABLE_DOCUMENTS` in `app.py`:

```python
AVAILABLE_DOCUMENTS = {
    "input10.txt": PROJECT_DIR / "input10.txt",
    "input.txt": PROJECT_DIR / "input.txt",
    "my-doc.txt": PROJECT_DIR / "my-doc.txt",
}
```

After changing a file, reload the app. If retrieval looks stale, clear the cache:

```bash
rm -rf .rag_cache/
```

**Tips for your own documents**

- Use clear headings (numbered sections like `1.2 Overview` work well)
- Plain `.txt` is supported
- Very short text (< 1 paragraph) may not benefit much from RAG

---

## Project structure

```
simple RAG x2/
├── input.txt          # Sample document 1
├── input10.txt        # Sample document 2
├── rag.py             # Chunking, hybrid search, generation, cache
├── app.py             # Streamlit UI
├── requirements.txt
├── README.md
├── .gitignore
├── .rag_cache/        # Auto-created embedding cache (not in git)
└── .venv/             # Your virtual environment (not in git)
```

---

## How it works

### Indexing (once per document)

```python
from rag import SimpleRAG

rag = SimpleRAG("input10.txt")
rag.load_and_index()
```

1. Read the `.txt` file
2. Split into **numbered sections** when headings are detected
3. **Embed** each chunk with `nomic-embed-text` via local Ollama (batched)
4. Store vectors in RAM and in `.rag_cache/`

### Querying (each question)

```python
answer, results = rag.query("What are the pre-conditions?", top_k=6)
```

1. Embed the question with `nomic-embed-text`
2. **Hybrid search** — semantic similarity + keyword matching, fused with RRF
3. **Boost** chunks matching section numbers in the question
4. Send top `k` chunks to `gpt-oss:latest`
5. Return the answer and retrieved chunks

---

## Changes (summary)

| Change | Why |
|--------|-----|
| **`input10.txt`** + document selector | Multi-section sample document |
| **Section-aware chunking** | Respects document structure instead of arbitrary character splits |
| **Hybrid retrieval** | Semantic + keyword matching |
| **Embedding cache** | Fast restarts |
| **`gpt-oss:latest`** | Stronger answer generation |
| **Score breakdown in UI** | Debug retrieval quality |

---

## Example questions

### `input.txt`

- *What is this topic about?*
- *What are the pre-conditions?*
- *What happens in step 5 of the service flow?*

### `input10.txt`

- *What is section 6.1 about?*
- *What are the pre-conditions for section 6.3?*
- *What is section 6.10 about?*

If answers look wrong, check **Retrieved context** and try increasing context chunks.

---

## Customization

Edit constants at the top of `rag.py`:

```python
LLM_MODEL = "gpt-oss:latest"
EMBED_MODEL = "nomic-embed-text"
DEFAULT_TOP_K = 6
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
```

After changing models: `ollama pull <model-name>`. After changing chunk settings: `rm -rf .rag_cache/`.

---

## Troubleshooting

### Missing Ollama models

```bash
ollama pull gpt-oss:latest
ollama pull nomic-embed-text
```

### Connection refused

Ensure Ollama is running: `ollama list`

### Slow first index

First embed of a document can take a minute. Later starts use `.rag_cache/`.

### Wrong retrieval after editing a document

```bash
rm -rf .rag_cache/
streamlit run app.py
```

---

## What this project does NOT do

| Not included | Why |
|--------------|-----|
| Vector database (Chroma, Pinecone) | NumPy + `.rag_cache/` is enough for one document at a time |
| PDF / Word parsing | Plain `.txt` only |
| Chat history | Each question is independent |
| Cloud APIs | Everything runs locally via Ollama |
| Cross-encoder reranking | Hybrid RRF + keyword boost only |

---

## Git setup

The repo is ready to version with git. Tracked files: source code, `requirements.txt`, `README.md`, and sample `input.txt` / `input10.txt`. Ignored: `.venv/`, `.rag_cache/`, `__pycache__/`, `.env`, lock files, and large binary documents.

```bash
cd "/path/to/simple RAG x2"
git init
git add .
git status   # review before committing
git commit -m "Initial commit: simple RAG x2"
```

---

## Quick reference

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull gpt-oss:latest
ollama pull nomic-embed-text
streamlit run app.py
```

---

## License

Use and modify this project freely.

---

## Advanced

### RRF in this project

This project uses **Reciprocal Rank Fusion (RRF)** to combine two different retrieval signals:

1. **Semantic ranking** from embedding cosine similarity
2. **Keyword ranking** from exact/partial term matches (including section-like tokens such as `6.3.2`)

Instead of trusting only one signal, RRF merges both ranked lists into one final ranking.

#### Why RRF helps

- Semantic retrieval is strong for meaning, but can miss exact labels.
- Keyword retrieval is strong for exact identifiers, but can miss paraphrases.
- RRF is a simple, robust way to keep the strengths of both without heavy tuning.

#### RRF formula

For each document/chunk `d`:

```text
score(d) = Σ ( w_i / (k + rank_i(d)) )
```

Where:

- `rank_i(d)` = 1-based rank of chunk `d` in ranking `i`
- `w_i` = weight for ranking `i`
- `k` = damping constant (larger = less emphasis on top-most positions)

#### How RRF is implemented here

In `rag.py`, `_retrieve()` does:

1. Build semantic scores (`semantic`) and keyword scores (`keyword`)
2. Sort each into ranked candidate lists (`sem_order`, `kw_order`)
3. Fuse with RRF into `fused`
4. Apply section-number boost if the question contains section-like tokens
5. Return top `k` chunks by fused score

Current constants:

- `RRF_K = 60`
- `SEMANTIC_WEIGHT = 0.5`
- `KEYWORD_WEIGHT = 0.5`
- `RETRIEVAL_CANDIDATES = 30`

#### Pseudocode (matching this repo)

```python
fused = zeros(num_chunks)
for rank, idx in enumerate(sem_order):
    fused[idx] += SEMANTIC_WEIGHT / (RRF_K + rank + 1)
for rank, idx in enumerate(kw_order):
    fused[idx] += KEYWORD_WEIGHT / (RRF_K + rank + 1)
```

Then the app reports per-hit:

- fused score
- semantic score
- keyword score

So you can inspect *why* each chunk was retrieved.

#### Further reading on RRF

- Original RRF paper: Cormack, Clarke, and Buettcher, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods* (SIGIR 2009): [ACM Digital Library](https://dl.acm.org/doi/10.1145/1571941.1572114)
- Practical hybrid search discussion (dense + sparse + fusion) in modern retrieval systems: [Pinecone — Hybrid Search](https://www.pinecone.io/learn/hybrid-search/)

### Keyword scoring

Keyword scoring is implemented in `_query_terms()` and `_keyword_score()` in `rag.py`. It is the second signal that RRF merges with semantic search.

#### Step 1 — Extract terms from the question

Three regex passes pull tokens from the query:

| Pattern | Example matches |
|---------|-----------------|
| `\b\d+(?:\.\d+)+\b` | `6.3`, `6.3.2`, `6.37.6` |
| `\b(PR\s+\d+...\d+)\b` | `PR 6.2.6-1` |
| `[A-Za-z][A-Za-z0-9_-]{2,}` | `pre`, `conditions`, `connected` |

Duplicates are removed (case-insensitive).

#### Step 2 — Score each chunk

For every chunk, the scorer asks simple **yes/no questions** for each query term — it does not count *how many times* a word appears (that is what “binary” means here: match or no match, not a learned model).

Rules are **fixed in code** (not learned from data). That is what “hand-tuned” means: weights like 1.0, 4.0, and 5.0 were chosen directly in `rag.py`.

For each term extracted from the question:

- **Pick a weight** — plain words = 1.0, section numbers (e.g. `6.3.2`) = 4.0, requirement-style IDs (e.g. `PR 6.2.6-1`) = 5.0
- **Text match** — if the term appears anywhere in the chunk body (case-insensitive substring), add that weight
- **Section label match** — if the chunk’s stored section label (`section_id`, e.g. `6.3.2`) equals the term or starts with `term.`, add weight × 1.5
- **Parent section match** — if the chunk’s parent section label (`use_case_id`, e.g. `6.3`) matches the term, add the weight again

The final score is **normalized to 0–1**: `score / max_score`, where `max_score` is the sum of all term weights if every rule fired for every term.

#### Step 3 — Fuse with semantic search

Keyword scores are **not** used alone for the final ranking. Chunks are sorted by keyword score to produce `kw_order`, then merged with the semantic ranking through RRF. **Section boosting** (+0.2 / +0.1 / +0.05) is applied after RRF on the fused score when the query contains section-like numbers.

### Keyword scoring vs BM25

**What “this project’s keyword score” means:** a small set of **if/then rules** in Python. For each query term, the code checks whether it appears in the chunk text or matches the chunk’s section labels, adds fixed point values, and normalizes. There is no statistical model training step.

| Aspect | This project's keyword score | BM25 |
|--------|------------------------------|------|
| **Approach** | Fixed rules in code: term present in text or section label → add points | Statistical formula from information retrieval research |
| **Term frequency** | Ignored — one match counts the same whether the word appears once or ten times | Repeated terms help, but with diminishing returns |
| **Document length** | Ignored — a long chunk is not penalized | Longer chunks are normalized so length does not dominate |
| **Rare vs common words** | Ignored — `the` and `6.3.2` use the same rules (except different fixed weights by term type) | Rare words across the corpus score higher than common ones |
| **Tokenization** | Regex on the question; substring search in chunk text | Usually proper word tokens; optional stemming |
| **Section structure** | Uses chunk labels (`section_id`, `use_case_id`) for extra points | Treats the chunk as flat text only |
| **Score range** | 0–1 per query (normalized) | Unbounded positive scores |
| **Index** | Scans all chunks on each query | Often uses a pre-built inverted index |

**In plain terms:**

- **This implementation** checks “is this term or section number in this chunk?” and adds predetermined points. Good for exact labels like `6.3.2` or `PR 6.2.6-1`, cheap to run, no search index to maintain.
- **BM25** scores how well a chunk matches a query using word frequency, document length, and how rare each word is in the whole collection. Stronger for free-form questions when you have many documents and no section labels.

**Why BM25 is not used here:** with ~130 chunks and numbered section headings, the custom scorer is enough and keeps dependencies minimal. BM25 would help more with thousands of chunks, noisier text, or mostly prose queries without section numbers.

**Which signal usually wins:**

| Query type | Dominant signal |
|------------|-----------------|
| *“section 6.3.2 pre-conditions”* | Keyword (text + section labels) |
| *“how does edge resource sharing work?”* | Semantic (embeddings) |
| *“PR 6.9.6-2 interoperability”* | Keyword for the ID, semantic for “interoperability” — RRF combines both |

Neither pure embeddings nor this keyword score covers every query type alone; that is why hybrid retrieval is used.

