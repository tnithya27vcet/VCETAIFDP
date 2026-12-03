# ============================================================
# Program 10 (Task 4 bonus answer): Many PDFs, with file-name sources
# ------------------------------------------------------------
# Purpose : Build ONE RAG system over a whole folder of PDFs and
#           show the FILE NAME and PAGE of every source.
#
# Uses build_index() and ask() from Program 8 (imported automatically).
#
# Before running:
#   1. Create a folder named  docs  inside this folder.
#   2. Put 2 or 3 PDF files in it (for example, copy the sample
#      handbook and add your own notes or circulars).
#   3. Internet connection, and GROQ_API_KEY saved in the .env file.
#
# How to run:
#   python program10_many_pdfs.py
#
# Expected output:
#   The "pages -> chunks" summary, the answer, and lines such as:
#     source: Vellalar_Academic_Regulations_Sample.pdf, page 1
# ============================================================

import glob                                        # finds files whose names match a pattern
from program8_rag_functions import build_index, ask

# Every file ending in .pdf inside the "docs" folder
pdfs = glob.glob("docs/*.pdf")

# Stop with a clear message if the folder is missing or has no PDFs
if not pdfs:
    raise SystemExit("No PDFs found. Create a 'docs' folder here and put 2 or 3 PDF files in it.")

print("PDFs found:")
for p in pdfs:
    print("  ", p)

# Index ALL the PDFs into one database
dept_db = build_index(pdfs, "chroma_department")

question = "What is the minimum attendance?"
answer, sources = ask(dept_db, question)

print("\nQ:", question)
print("A:", answer)
for file, page in sources:                         # each source is a (file name, page) pair
    print(f"  source: {file}, page {page}")
