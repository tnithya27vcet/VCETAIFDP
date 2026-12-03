import json
import os
import time
import faiss
import numpy as np
from fastembed import TextEmbedding

from rag.config import DOCS_DIR, EMBED_MODEL, INDEX_DIR
from rag.ingest import chunk_pages, load_pdfs

_embedder = None


def get_embedder() -> TextEmbedding:
    """Load and cache the FastEmbed TextEmbedding model so it is only initialized once."""
    global _embedder
    if _embedder is None:
        _embedder = TextEmbedding(model_name=EMBED_MODEL)
    return _embedder


def embed(texts: list[str]) -> np.ndarray:
    """Embed texts and return a float32 numpy array of L2-normalised vectors."""
    embedder = get_embedder()
    vectors = np.array(list(embedder.embed(texts)), dtype="float32")
    # L2-normalise so that inner product (IndexFlatIP) equals cosine similarity
    faiss.normalize_L2(vectors)
    return vectors


def build_index(docs_dir: str = DOCS_DIR, index_dir: str = INDEX_DIR) -> tuple[int, int]:
    """Load and chunk PDFs, embed chunks, and save FAISS index + chunks.json."""
    pages = load_pdfs(docs_dir)
    if not pages:
        raise ValueError(f"No extractable text found in PDFs under '{docs_dir}'.")

    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError(f"No chunks produced from PDFs under '{docs_dir}'.")

    vectors = embed([c["text"] for c in chunks])
    dim = vectors.shape[1]

    # IndexFlatIP computes exact inner product; with L2-normalised vectors this is cosine similarity
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    os.makedirs(index_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(index_dir, "faiss.index"))

    chunks_path = os.path.join(index_dir, "chunks.json")
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    return len(chunks), dim


if __name__ == "__main__":
    start = time.perf_counter()
    num_chunks, dim = build_index(DOCS_DIR, INDEX_DIR)
    elapsed = time.perf_counter() - start
    print(f"Indexed {num_chunks} chunks, dimension {dim}, in {elapsed:.2f}s")
