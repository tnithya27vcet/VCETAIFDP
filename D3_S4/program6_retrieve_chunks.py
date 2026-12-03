# ============================================================
# Program 6 (Step 5): Retrieve the most relevant chunks
# ------------------------------------------------------------
# Purpose : Semantic search over the handbook - the "R" in RAG.
#           The question is turned into a vector, and ChromaDB
#           finds the 4 chunks whose vectors are closest to it.
#
# Before running:
#   - Run Program 5 first, so the "chroma_regulations" folder exists.
#   - No Groq API key is needed (no LLM is used here).
#
# How to run:
#   python program6_retrieve_chunks.py
#
# Expected output:
#   Four chunks, each with its page number and distance.
#   One of them (usually the 4th) is from page 1 and contains
#   "minimum attendance of 80 percent".
#
# Why k = 4 and not 3?
#   The correct chunk also contains the handbook's title and
#   introduction, which "dilutes" its meaning. Our small embedding
#   model therefore ranks it 4th. With k = 3 it would be MISSED, and
#   the LLM could not answer. Retrieving one extra chunk fixes this.
#   (Try changing k to 3 and run again to see the problem yourself.)
#
# Notes:
#   - Chroma reports a DISTANCE: a LOWER number means MORE similar.
#   - This is the most important step to check. If retrieval finds
#     the right chunk, the final answer is almost always right.
#     When an answer is wrong, look here first.
#   - Lines such as "NOTE: Redirects are currently not supported" or
#     "Loading weights: 100%" come from the libraries; ignore them.
# ============================================================

import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DB_DIR = "chroma_regulations"

# Stop with a clear message if Program 5 has not been run yet
if not os.path.exists(DB_DIR):
    raise SystemExit(f"Folder '{DB_DIR}' not found. Run program5_store_in_chromadb.py first.")

# Use the SAME embedding model that was used to store the chunks (Program 5)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Open the saved database (nothing is re-embedded here; it is read from disk)
vectordb = Chroma(
    persist_directory=DB_DIR,
    embedding_function=embeddings,     # needed to turn each QUESTION into a vector
    collection_name="regulations",     # same name as in Program 5
)

question = "What is the minimum attendance required to write the exam?"
print("Question:", question, "\n")

# 1. embed the question with the same model
# 2. find the k=4 chunk vectors nearest to the question vector
# Returns a list of (chunk, distance) pairs, best match first
results = vectordb.similarity_search_with_score(question, k=4)

for doc, score in results:
    # Chroma's score is a distance: LOWER = MORE similar
    print(f"--- page {doc.metadata['page'] + 1} | distance {score:.3f} ---")
    print(doc.page_content[:250], "\n")            # first 250 characters of the chunk
