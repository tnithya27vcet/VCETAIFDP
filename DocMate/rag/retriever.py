import argparse
import json
import os
import re
import faiss
from rank_bm25 import BM25Okapi

from rag.config import INDEX_DIR, TOP_K
from rag.indexer import embed


def tokenize(text: str) -> list[str]:
    """Lowercase and extract word tokens for BM25."""
    return re.findall(r"\w+", text.lower())


def reciprocal_rank_fusion(
    rankings: list[list[tuple[int, float]]],
    k: int = 60,
) -> dict[int, float]:
    """Combine multiple ranked (chunk_id, score) lists using Reciprocal Rank Fusion."""
    rrf_scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, (cid, _) in enumerate(ranking, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
    return rrf_scores


class HybridRetriever:
    """Combines FAISS vector search and BM25 keyword search using Reciprocal Rank Fusion."""

    def __init__(self, index_dir: str = INDEX_DIR):
        index_path = os.path.join(index_dir, "faiss.index")
        chunks_path = os.path.join(index_dir, "chunks.json")

        self.index = faiss.read_index(index_path)
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        tokenized_corpus = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def vector_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Embed query and return top k (chunk_id, cosine_similarity) pairs."""
        k = min(k, len(self.chunks))
        if k == 0:
            return []
        q_vec = embed([query])
        scores, indices = self.index.search(q_vec, k)
        return [
            (int(idx), float(score))
            for idx, score in zip(indices[0], scores[0])
            if idx != -1
        ]

    def keyword_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Score chunks with BM25 and return top k (chunk_id, bm25_score) pairs."""
        k = min(k, len(self.chunks))
        if k == 0:
            return []
        tokens = tokenize(query)
        scores = self.bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(int(i), float(scores[i])) for i in top_indices]

    def search(self, query: str, k: int = TOP_K) -> list[dict]:
        """Fuse vector and keyword rankings with Reciprocal Rank Fusion (k=60)."""
        candidates_k = 3 * k
        vec_results = self.vector_search(query, candidates_k)
        kw_results = self.keyword_search(query, candidates_k)

        vec_sim_map = {cid: sim for cid, sim in vec_results}
        rrf_scores = reciprocal_rank_fusion([vec_results, kw_results], k=60)

        ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:k]

        results = []
        for cid in ranked_ids:
            chunk = self.chunks[cid]
            results.append({
                "source": chunk["source"],
                "page": chunk["page"],
                "text": chunk["text"],
                "rrf_score": rrf_scores[cid],
                "similarity": vec_sim_map.get(cid, 0.0),
            })
        return results


def _print_chunk_line(prefix: str, chunk: dict, score_label: str, score_val: float) -> None:
    snippet = chunk["text"][:80].replace("\n", " ")
    print(f"{prefix} [{chunk['source']}, p.{chunk['page']}] {score_label}={score_val:.4f} | {snippet}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid RAG retriever")
    parser.add_argument("question", type=str, help="Query string")
    parser.add_argument("--compare", action="store_true", help="Also print vector-only and keyword-only top 3")
    args = parser.parse_args()

    retriever = HybridRetriever(INDEX_DIR)

    print("=== Hybrid Results ===")
    for i, res in enumerate(retriever.search(args.question, k=TOP_K), start=1):
        _print_chunk_line(f"{i}.", res, "sim", res["similarity"])

    if args.compare:
        print("\n=== Vector-Only Top 3 ===")
        for i, (cid, sim) in enumerate(retriever.vector_search(args.question, 3), start=1):
            _print_chunk_line(f"{i}.", retriever.chunks[cid], "sim", sim)

        print("\n=== Keyword-Only Top 3 ===")
        for i, (cid, score) in enumerate(retriever.keyword_search(args.question, 3), start=1):
            _print_chunk_line(f"{i}.", retriever.chunks[cid], "bm25", score)
