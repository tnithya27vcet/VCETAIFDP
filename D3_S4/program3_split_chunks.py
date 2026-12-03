# ============================================================
# Program 3 (Step 2): Split the pages into chunks
# ------------------------------------------------------------
# Purpose : Cut the 5 pages into smaller pieces ("chunks") of
#           at most 500 characters, with 50 characters shared
#           (overlap) between neighbouring chunks.
#
# Why chunk?
#   A small, focused piece of text is found more precisely than
#   a whole page, and it keeps the prompt we send to the LLM short.
#
# Why overlap?
#   If a sentence is cut at a chunk boundary, the overlap keeps
#   part of it in BOTH chunks, so its meaning is not lost.
#
# Before running:
#   - Vellalar_Academic_Regulations_Sample.pdf must be in this folder.
#   - No internet or API key is needed for this program.
#
# How to run:
#   python program3_split_chunks.py
#
# Expected output:
#   Number of chunks: 15
#   ...then the page number, length and first 200 characters of
#   the first three chunks.
#
# Note: every chunk keeps the metadata (file name and page number)
#       of the page it came from.
# ============================================================

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF = "Vellalar_Academic_Regulations_Sample.pdf"

# Step 1 again (from Program 2): load the PDF, one Document per page
docs = PyPDFLoader(PDF).load()

# RecursiveCharacterTextSplitter tries to split at paragraphs first,
# then at lines, then at spaces between words, so chunks stay readable.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,      # each chunk has at most 500 characters
    chunk_overlap=50,    # neighbouring chunks share up to 50 characters
)

# split_documents() splits every page and copies its metadata to each chunk
chunks = splitter.split_documents(docs)

print("Pages:", len(docs))
print("Number of chunks:", len(chunks))

# Preview the first three chunks
for c in chunks[:3]:
    page = c.metadata["page"] + 1                  # +1 for human page numbers
    print(f"\n--- page {page}, {len(c.page_content)} chars ---")
    print(c.page_content[:200])                    # first 200 characters of the chunk
