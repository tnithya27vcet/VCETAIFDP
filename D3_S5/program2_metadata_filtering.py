# ============================================================
# Program 2 (Step A2): Metadata filtering
# ------------------------------------------------------------
# Purpose : Ask the same VAGUE question, "What is the fee?", twice:
#             1. searching the WHOLE handbook (no filter)
#             2. searching ONLY chunks labelled "Examinations"
#           and compare which chunks come back.
#
# How a filter works:
#   filter=None                        -> search every chunk
#   filter={"section": "Examinations"} -> search only chunks whose
#                                         metadata "section" is
#                                         "Examinations"
#   The filter narrows the search BEFORE similarity is computed.
#
# Teaching point:
#   Real uses: search only this semester's syllabus, only one
#   department's circulars, or only one subject's notes.
#
# Before running:
#   - Run Program 1 first (it builds the "chroma_regulations_v2" index).
#   - No LLM and no Groq key needed here: this is retrieval only.
#
# How to run:
#   python program2_metadata_filtering.py
#
# Expected output:
#   --- No filter ---         -> chunks about TUITION fees (page 4)
#   --- Examinations only --- -> chunks about PHOTOCOPY and
#                                REVALUATION fees (page 3)
#   (Without a filter the exact pages may vary a little,
#    because the question is deliberately vague.)
# ============================================================

from program1_index_with_metadata import open_index   # re-use Program 1's saved index

vectordb = open_index()

q = "What is the fee?"           # deliberately vague: the handbook has many different fees

# Two searches: (label to print, filter to use)
searches = [("No filter", None),
            ("Examinations only", {"section": "Examinations"})]

for label, f in searches:
    print(f"--- {label} ---")
    # k=2 -> return the 2 most similar chunks
    for d in vectordb.similarity_search(q, k=2, filter=f):
        # Show the labels from Program 1, then the first 90 characters of the chunk
        print(f"  page {d.metadata['page_no']} ({d.metadata['section']}): {d.page_content[:90]}...")
