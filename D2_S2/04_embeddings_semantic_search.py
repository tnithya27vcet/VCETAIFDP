"""
============================================================
Program 4 (Demo 3): Sentence embeddings and semantic search
FDP Session 2: NLP and Transformers
============================================================

WHAT THIS PROGRAM DOES
    An EMBEDDING is a list of numbers that represents the MEANING
    of a sentence. Sentences with similar meaning get similar
    numbers, even if they use different words.

    1. Creates embeddings: turns four sentences into vectors of
       384 numbers each.
    2. Compares every pair with COSINE SIMILARITY
       (close to 1 = similar meaning, close to 0 = unrelated).
    3. Semantic search: finds the college notice that best answers
       a question, by MEANING rather than by matching words.

HOW TO RUN
    python 04_embeddings_semantic_search.py

EXPECTED OUTPUT (approximate)
    - Embedding shape: (4, 384)
    - The two exam questions (same meaning) score the highest,
      about 0.7. Pairs with different meanings score lower,
      about 0.1 - 0.4.
    - Note: scores are not percentages. Compare them with each
      other: the higher the score, the closer the meaning.
    - For "When should I pay my college fees?", the top result is
      the tuition payment notice, even though that notice does not
      contain the word "fees".

KEY POINT - THE BRIDGE TO RAG
    This is exactly the RETRIEVAL step of RAG (Retrieval-Augmented
    Generation). Replace the five notices with thousands of chunks
    from PDFs, store the vectors in a vector database, and you have
    the "R" in RAG (Session 4).
============================================================
"""

# SentenceTransformer loads the embedding model.
# util has ready-made helpers for cosine similarity and searching.
from sentence_transformers import SentenceTransformer, util

# A small, fast embedding model: each sentence -> 384 numbers
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# ==========================================================
# Part 1: Each sentence becomes a 384-number vector
# ==========================================================
print("=" * 50)
print("1. SENTENCE EMBEDDINGS")
print("=" * 50)

sentences = [
    "When is the semester exam?",
    "What is the exam schedule for this term?",   # same meaning as sentence 1, different words
    "How do I pay the tuition fee?",
    "The canteen serves lunch at 1 pm.",
]

# encode() turns every sentence into a vector.
# Result shape: (number of sentences, 384) -> here (4, 384)
emb = model.encode(sentences)
print("Embedding shape:", emb.shape)

# The numbers themselves are not human-readable;
# only their comparison with other vectors is useful.
print("First 5 numbers of sentence 1:", emb[0][:5])


# ==========================================================
# Part 2: Similarity between every pair of sentences
# ==========================================================
print()
print("=" * 50)
print("2. COSINE SIMILARITY BETWEEN EVERY PAIR")
print("=" * 50)

# cos_sim compares every vector with every other vector.
# Result: a 4 x 4 table. scores[i][j] = similarity of sentence i and sentence j.
scores = util.cos_sim(emb, emb)

# Two loops visit each pair only once (j always starts after i),
# so we skip comparing a sentence with itself and avoid duplicates.
for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        print(f"{scores[i][j]:.2f}  {sentences[i]}  <->  {sentences[j]}")


# ==========================================================
# Part 3: Semantic search - meaning, not keywords
# ==========================================================
print()
print("=" * 50)
print("3. SEMANTIC SEARCH")
print("=" * 50)

# Our small "document collection"
notices = [
    "Last date for tuition payment is 15 December.",
    "The library will remain closed on Saturday.",
    "Semester practical examinations start on 5 January.",
    "Bus route 7 is changed due to road work.",
    "Hostel students must return by 9 pm.",
]

# Embed all notices ONCE and keep the vectors.
# convert_to_tensor=True returns a PyTorch tensor, which util.semantic_search expects.
notice_emb = model.encode(notices, convert_to_tensor=True)

# The user's question. Note: it says "fees", not "tuition".
query = "When should I pay my college fees?"
q_emb = model.encode(query, convert_to_tensor=True)

# semantic_search finds the top_k most similar notices.
# It returns one list of results per query; we have one query, so we take [0].
# Each result is a dictionary: {'corpus_id': index of the notice, 'score': similarity}
hits = util.semantic_search(q_emb, notice_emb, top_k=2)[0]

print("Query:", query)
for h in hits:
    # corpus_id is the position of the matched notice in the notices list
    print(f"{h['score']:.2f}  {notices[h['corpus_id']]}")
