# ============================================================
# Program 9 (Task 3 answer): Chunk size experiment
# ------------------------------------------------------------
# Purpose : Show how the CHUNK SIZE changes retrieval quality.
#           We build three separate indexes of the same PDF with
#           different chunk settings, then ask each one the same
#           three questions.
#
# Uses build_index() and ask() from Program 8 (no need to run
# Program 8 first; it is imported automatically).
#
# Before running:
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#
# How to run:
#   python program9_chunk_size_experiment.py
#
# Correct answers (from the handbook):
#   Q1: up to 4 books for 14 days                                   (page 5)
#   Q2: at least 27/60 in the end semester exam and 50/100 overall  (page 3)
#   Q3: cannot write that course's exam and must re-register        (page 1)
#
# Expected output:
#   chunk_size / overlap   Chunks   Result
#   200 / 0                38       Small chunks can cut a rule in half, so an
#                                   answer may be incomplete (e.g. Q3 may miss
#                                   "re-register")
#   500 / 50               15       All three correct - best for this document
#   1000 / 100             9        Correct, but each chunk mixes several rules,
#                                   so answers may add unrelated details
#
# Teaching point:
#   The best chunk size depends on the document. Short rules suit
#   about 500 characters; dense technical notes often suit 800-1,000.
# ============================================================

from program8_rag_functions import build_index, ask    # our reusable functions from Program 8

PDF = "Vellalar_Academic_Regulations_Sample.pdf"

questions = ["How many books can a student borrow, and for how long?",
             "What marks are needed to pass a theory course?",
             "What happens if a student's attendance is below 70 percent?"]

# Each pair is (chunk_size, chunk_overlap)
settings = [(200, 0), (500, 50), (1000, 100)]

# Build one index per setting (each in its own folder), then ask the same questions
for size, overlap in settings:
    print(f"\n========== chunk_size={size}, chunk_overlap={overlap} ==========")
    db = build_index([PDF], f"chroma_test_{size}", size, overlap)
    for q in questions:
        answer, sources = ask(db, q)
        print(f"  [{size}] {q}\n     -> {answer}\n")
