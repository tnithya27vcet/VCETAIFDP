# ============================================================
# Program 2 (Step 1): Load the PDF
# ------------------------------------------------------------
# Purpose : Read the college handbook PDF, page by page, and
#           keep the page number so we can show it later as a
#           source (citation).
#
# PyPDFLoader returns a list of "Documents", ONE per page.
# Each Document has two parts:
#   page_content : the text of that page
#   metadata     : extra information, such as
#                    "source" -> the PDF file name
#                    "page"   -> the page number (starts from 0!)
#
# Before running:
#   - Vellalar_Academic_Regulations_Sample.pdf must be in this folder.
#   - No internet or API key is needed for this program.
#
# How to run:
#   python program2_load_pdf.py
#
# Expected output:
#   Pages loaded: 5
#   Metadata: Vellalar_Academic_Regulations_Sample.pdf | page index: 0
#   ...then the first 300 characters of page 1.
#
# Note: "page" starts from 0, so page 1 of the PDF has page index 0.
#       We add 1 whenever we show a page number to a person.
# ============================================================

from langchain_community.document_loaders import PyPDFLoader   # reads text from PDF files

PDF = "Vellalar_Academic_Regulations_Sample.pdf"   # must be in the same folder as this program

# .load() reads the whole PDF and gives back a list: one Document per page
docs = PyPDFLoader(PDF).load()

print("Pages loaded:", len(docs))

# Look at the first page (index 0 in the Python list)
first_page = docs[0]
print("Metadata:", first_page.metadata["source"], "| page index:", first_page.metadata["page"])
print("Shown to users as: page", first_page.metadata["page"] + 1)   # +1 for human page numbers

print("\n--- First 300 characters of page 1 ---")
print(first_page.page_content[:300])               # [:300] = only the first 300 characters
