# ============================================================
# Program 4 (Step 3): Turn text into vectors (embeddings)
# ------------------------------------------------------------
# Purpose : Load an EMBEDDING model and convert a phrase into a
#           vector (a list of numbers that captures its meaning).
#
# Which model?
#   Groq Cloud gives us the LLM for answers, but Groq does not
#   offer an embedding model. So we use "all-MiniLM-L6-v2", the
#   same small sentence-embedding model from Session 2.
#     - It is about 90 MB and runs on a normal laptop CPU.
#     - It is downloaded ONCE from Hugging Face the first time
#       (internet needed), then reused from the cache.
#     - It does NOT need Ollama.
#
# Teaching point:
#   Text with similar MEANING gets similar vectors. The SAME
#   embedding model must be used for the document chunks AND for
#   the user's questions, otherwise the vectors cannot be compared.
#
# How to run:
#   python program4_embeddings.py
#
# Expected output:
#   Vector length: 384
#   First 5 numbers: five small decimal numbers
#   ...then similarity scores showing that "minimum attendance"
#   is closer in meaning to the attendance sentence than to the
#   library sentence.
# ============================================================

from langchain_huggingface import HuggingFaceEmbeddings

# Load the embedding model (the first run downloads it, later runs use the cache)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# embed_query(): one piece of text -> one vector
vec = embeddings.embed_query("minimum attendance")
print("Vector length:", len(vec))                      # all-MiniLM-L6-v2 gives 384 numbers
print("First 5 numbers:", [round(v, 3) for v in vec[:5]])


# ------------------------------------------------------------
# Bonus: see "similar meaning = similar vector" with numbers.
# Cosine similarity measures how close two vectors point:
#   close to 1  -> very similar meaning
#   close to 0  -> unrelated
# ------------------------------------------------------------
def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))             # multiply matching numbers and add them
    size_a = sum(x * x for x in a) ** 0.5              # length of vector a
    size_b = sum(y * y for y in b) ** 0.5              # length of vector b
    return dot / (size_a * size_b)

sentences = ["Students must have 80 percent attendance to write the exam.",
             "A student can borrow four books from the library."]

print("\nSimilarity with 'minimum attendance':")
for s in sentences:
    score = cosine_similarity(vec, embeddings.embed_query(s))
    print(f"  {score:.3f}  <- {s}")
