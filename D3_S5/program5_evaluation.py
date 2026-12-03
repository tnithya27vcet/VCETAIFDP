# ============================================================
# Program 5 (Step A5): A small evaluation of the RAG app
# ------------------------------------------------------------
# Purpose : MEASURE retrieval and answer quality on 8 questions
#           whose correct answers we already know.
#
# Two measurements:
#   Retrieval hit rate : did the expected PAGE appear in the top 3
#                        retrieved chunks?
#   Answer accuracy    : does the answer contain the expected
#                        KEYWORD (for example "80")?
#
#   Two questions are deliberately OUTSIDE the handbook. For those,
#   the correct answer is "I could not find this in the documents."
#
# Teaching point:
#   With this program, every change (chunk size, k, THRESHOLD,
#   model) can be MEASURED in one run instead of judged by feel.
#   A FAIL is useful: print that question's chunks and decide
#   whether it is a retrieval problem or a generation problem.
#
# Before running:
#   - Run Program 1 first.
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#   - Makes about 6 calls to Groq (the 2 out-of-scope questions are
#     stopped by the guard and never reach the LLM).
#
# How to run:
#   python program5_evaluation.py
#
# Expected output:
#   One PASS/FAIL line per question, then a summary.
#   Expect retrieval hits of 8/8 and answer accuracy of 7 or 8 out of 8.
# ============================================================

from program3_reranking import retrieve
from program4_citations_and_guard import answer_with_citations

# Each test: (question, expected page or None, keyword that must appear in the answer)
test_set = [
    ("What is the minimum attendance to write the exam?", 1, "80"),
    ("How many marks is each continuous assessment test?", 2, "15"),
    ("What is the minimum end semester mark to pass?", 3, "27"),
    ("What is the photocopy fee for an answer script?", 3, "300"),
    ("What is the late fee per day for tuition?", 4, "100"),
    ("For how many days can I keep a library book?", 5, "14"),
    ("Who is the principal of the college?", None, "could not find"),   # not in the handbook
    ("What is the capital of France?", None, "could not find"),         # not in the handbook
]

hits = correct = 0                                   # running totals
for q, page, keyword in test_set:
    # Retrieval check: which pages did the top 3 chunks come from?
    ranked = retrieve(q)
    pages = {doc.metadata["page_no"] for doc, _ in ranked}   # a set of page numbers
    hit = page is None or page in pages              # out-of-scope questions count as a hit

    # Answer check: does the answer contain the expected keyword?
    reply, _ = answer_with_citations(q)
    ok = keyword.lower() in reply.lower()            # lower() makes the check case-insensitive

    hits += hit                                      # True counts as 1, False as 0
    correct += ok
    print(f"{'PASS' if ok else 'FAIL'} | retrieval {'hit ' if hit else 'MISS'} | {q}")

n = len(test_set)
print(f"\nRetrieval hit rate: {hits}/{n}   Answer accuracy: {correct}/{n}")
