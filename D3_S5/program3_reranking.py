# ============================================================
# Program 3 (Step A3): Re-ranking with a cross-encoder
# ------------------------------------------------------------
# Purpose : Improve retrieval precision, and get a relevance SCORE
#           we can trust.
#
# Two kinds of model, used together:
#   Embeddings (Programs 1-2) : FAST but approximate. The question
#       and each chunk are turned into vectors SEPARATELY and then
#       compared.
#   Cross-encoder (this program): SLOWER but more accurate. It reads
#       the question and ONE chunk TOGETHER and gives a score:
#       higher score = more relevant. Positive usually means
#       relevant; negative usually means not relevant.
#
# retrieve(question) does "fetch broad, then re-rank narrow":
#   1. Fetch 10 candidate chunks quickly with embeddings.
#   2. Re-score all 10 with the cross-encoder.
#   3. Keep the best 3.
#   An optional "section" filter (Program 2) can be passed.
#
# Teaching point:
#   The score GAP between relevant and irrelevant chunks is what
#   Program 4 uses to say "not found".
#
# Before running:
#   - Run Program 1 first.
#   - Internet the FIRST time (downloads the re-ranker, ~90 MB).
#   - No Groq key needed here: this is retrieval only.
#
# How to run:
#   python program3_reranking.py
#
# Expected output:
#   "How many books can I borrow?" -> the top chunk is from page 5
#                                     with a clearly POSITIVE score.
#   "Who is the principal...?"     -> all scores are LOW, usually
#                                     negative (no chunk is relevant).
#
# Programs 4 and 5 IMPORT retrieve() from this file.
# ============================================================

from sentence_transformers import CrossEncoder
from program1_index_with_metadata import open_index   # re-use Program 1's saved index

vectordb = open_index()

# A small cross-encoder trained to judge (question, passage) relevance.
# The first run downloads it (~90 MB); later runs use the cache.
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def retrieve(question, k_fetch=10, k_keep=3, section=None):
    """Return the best k_keep (chunk, score) pairs for the question, best first."""
    # Step 1: fast, broad search with embeddings
    kwargs = {"k": k_fetch}
    if section:                                        # optional metadata filter
        kwargs["filter"] = {"section": section}
    candidates = vectordb.similarity_search(question, **kwargs)
    if not candidates:                                 # nothing found (e.g. empty section)
        return []

    # Step 2: the cross-encoder scores each (question, chunk) pair together
    pairs = [(question, c.page_content) for c in candidates]
    scores = reranker.predict(pairs)                   # one number per pair: higher = more relevant

    # Step 3: sort by score (best first) and keep the top k_keep
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return ranked[:k_keep]


# ------------------------------------------------------------
# Demo. Runs ONLY when you run this file directly, NOT when
# Programs 4 and 5 import retrieve().
# ------------------------------------------------------------
if __name__ == "__main__":
    # One question the handbook answers, one it does not
    for q in ["How many books can I borrow?", "Who is the principal of the college?"]:
        print(f"\n{q}")
        for doc, score in retrieve(q):
            print(f"  score {score:6.2f} | page {doc.metadata['page_no']} | {doc.page_content[:70]}...")
