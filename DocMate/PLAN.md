# DocMate — Implementation Plan

**Goal:** A small RAG (Retrieval-Augmented Generation) web app where students upload course PDFs and ask questions. DocMate answers **only** from the uploaded PDFs and cites the **file name** and **page number** for each fact.

## Fixed Technical Stack
- **Python:** 3.13 in `.venv`
- **PDF Parsing:** PyMuPDF (`import pymupdf`)
- **Chunking:** Custom ~800-character chunks with 120-character overlap, preferring sentence boundaries
- **Embeddings:** FastEmbed (`BAAI/bge-small-en-v1.5`)
- **Vector Index:** FAISS (`faiss-cpu`, `IndexFlatIP` with L2-normalised vectors) stored in `index/`
- **Keyword Search:** `rank-bm25` (`BM25Okapi`)
- **Hybrid Search:** Reciprocal Rank Fusion (`k = 60`) combining FAISS and BM25 rankings
- **LLM:** Ollama (`llama3.2:3b`) or Groq (`llama-3.1-8b-instant`), selected via `LLM_PROVIDER` in `.env`
- **UI & Tooling:** Streamlit, `python-dotenv`, `pytest` (no LangChain or LlamaIndex)

---

## Project Structure & File Responsibilities

### Root Files
- **`requirements.txt`** — Lists exact Python dependencies (`pymupdf`, `fastembed`, `faiss-cpu`, `rank-bm25`, `ollama`, `groq`, `streamlit`, `python-dotenv`, `pytest`).
- **`.env.example`** — Template environment file documenting `LLM_PROVIDER` (`ollama` or `groq`), `GROQ_API_KEY`, and optional model/path overrides.
- **`.gitignore`** — Excludes `.venv/`, `.env`, `index/`, `__pycache__/`, `.pytest_cache/`, and uploaded/temporary PDFs if needed.
- **`README.md`** — Setup instructions (creating `.venv` with Python 3.13, installing requirements, configuring `.env`, running Streamlit and `pytest`).
- **`app.py`** — Streamlit web interface:
  - Sidebar for uploading PDFs into `docs/` and triggering indexing.
  - Chat/question-answering interface displaying answers grounded in the PDFs along with source citations (file name and page number).

### `rag/` Package
- **`rag/__init__.py`** — Marks `rag/` as a Python package and exposes key public interfaces if needed.
- **`rag/config.py`** — Loads `.env` via `python-dotenv` and defines central constants and settings:
  - Paths (`DOCS_DIR = "docs"`, `INDEX_DIR = "index"`)
  - Chunking parameters (`CHUNK_SIZE = 800`, `CHUNK_OVERLAP = 120`)
  - Model names (`EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"`, `OLLAMA_MODEL = "llama3.2:3b"`, `GROQ_MODEL = "llama-3.1-8b-instant"`)
  - Retrieval settings (`RRF_K = 60`, top-k defaults) and `LLM_PROVIDER` / `GROQ_API_KEY`.
- **`rag/ingest.py`** — PDF reading and chunking:
  - `extract_pages(pdf_path)` — Uses `pymupdf` to extract text page by page, returning `(page_number, text)` records with the source file name.
  - `chunk_text(text, chunk_size=800, overlap=120)` — Splits text into ~800-character chunks with 120-character overlap, cutting at sentence endings where possible.
  - `ingest_pdfs(docs_dir)` — Processes all PDFs in `docs/` into structured chunk records (`text`, `source`, `page`, `chunk_id`).
- **`rag/indexer.py`** — Embedding, FAISS index, and BM25 index management:
  - `get_embedder()` — Initializes FastEmbed (`BAAI/bge-small-en-v1.5`).
  - `build_index(chunks, index_dir)` — Computes L2-normalised embeddings, builds a `faiss.IndexFlatIP` index, builds a `BM25Okapi` index, and saves the FAISS index + chunk metadata/BM25 corpus to `index/`.
  - `load_index(index_dir)` — Loads the saved FAISS index, chunk metadata, and BM25 index from `index/`.
- **`rag/retriever.py`** — Hybrid search with Reciprocal Rank Fusion:
  - `faiss_search(query, embedder, faiss_index, chunks, top_k)` — Embeds and L2-normalises the query, searches `IndexFlatIP`, and returns ranked chunk indices.
  - `bm25_search(query, bm25_index, top_k)` — Tokenizes the query, scores with `BM25Okapi`, and returns ranked chunk indices.
  - `reciprocal_rank_fusion(rankings, k=60)` — Combines FAISS and BM25 ranked lists using RRF (`1 / (k + rank)`).
  - `retrieve(query, index_dir, top_k=5)` — Runs hybrid search and returns the top-k chunk records with `source` and `page`.
- **`rag/generator.py`** — Grounded answer generation:
  - `build_prompt(query, contexts)` — Formats retrieved chunks (with file name and page number) and instructs the LLM to answer **only** from the provided context and cite `[filename, p. X]` for each fact, or say it cannot find the answer in the PDFs.
  - `generate_answer(query, contexts)` — Routes to Ollama (`llama3.2:3b`) or Groq (`llama-3.1-8b-instant`) based on `LLM_PROVIDER` and returns the answer text.

### Data, Tests, and Evaluation Folders
- **`docs/`** — Directory where uploaded course PDFs are stored.
- **`index/`** — Directory created by the app to persist the FAISS index and chunk metadata.
- **`tests/`** — `pytest` unit tests covering chunking, ingestion, indexing, hybrid RRF retrieval, and prompt/generator behavior (with mocked LLM calls).
- **`eval/`** — Evaluation scripts/datasets for checking retrieval quality and citation accuracy on sample course PDFs.

---

## Build Order (One File per Step)

1. **`requirements.txt`** — Define all project dependencies.
2. **`.env.example`** — Define environment configuration template.
3. **`.gitignore`** — Configure ignored files and folders.
4. **`rag/__init__.py`** — Initialize the `rag` package.
5. **`rag/config.py`** — Implement configuration and environment loading.
6. **`rag/ingest.py`** — Implement PyMuPDF page extraction and sentence-aware chunking.
7. **`rag/indexer.py`** — Implement FastEmbed embeddings, FAISS `IndexFlatIP`, and BM25 persistence.
8. **`rag/retriever.py`** — Implement FAISS + BM25 search and Reciprocal Rank Fusion (`k = 60`).
9. **`rag/generator.py`** — Implement grounded prompting and Ollama/Groq LLM calls.
10. **`app.py`** — Build the Streamlit web interface for PDF upload, indexing, and Q&A with citations.
11. **`tests/`** — Add `pytest` tests for ingestion, indexing, retrieval, and generation.
12. **`eval/`** — Add evaluation script/cases for end-to-end verification.
13. **`README.md`** — Document setup, configuration, and usage instructions.
