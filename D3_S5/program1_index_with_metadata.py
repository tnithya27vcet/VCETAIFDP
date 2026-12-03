# ============================================================
# Program 1 (Step A1): Rebuild the index with section metadata
# ------------------------------------------------------------
# Purpose : Load the handbook PDF as in Session 4, but FIRST add
#           two of our own labels (metadata) to every page:
#             page_no : the human page number (1-5), so we no
#                       longer need to add 1 every time.
#             section : the handbook section on that page
#                       (Attendance, Internal Assessment,
#                        Examinations, Fees, Library and Conduct).
#           Then chunk, embed and store everything in a NEW index
#           folder, "chroma_regulations_v2". Every chunk inherits
#           (copies) the labels of the page it came from.
#
# Models used:
#   - Embeddings : all-MiniLM-L6-v2, runs on your computer
#                  (Groq does not offer an embedding model).
#   - No LLM is needed in this program.
#
# Teaching point:
#   Metadata labels make two improvements possible:
#     - filtering the search by section   (Program 2)
#     - showing richer sources/citations  (Program 4)
#
# Before running:
#   - Vellalar_Academic_Regulations_Sample.pdf must be in this folder.
#   - Internet the FIRST time (downloads the embedding model, ~90 MB).
#
# How to run:
#   python program1_index_with_metadata.py
#
# Expected output:
#   Chunks: 15 | example metadata: Attendance 1
#
# IMPORTANT: Run this program FIRST. Programs 2-5 and
#            rag_app_v2.py open the index that it saves.
# ============================================================

import os                                        # to check whether the index folder exists
import shutil                                    # to delete an old index folder
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

PDF = "Vellalar_Academic_Regulations_Sample.pdf"
DB_DIR = "chroma_regulations_v2"                 # a NEW folder, separate from Session 4's index
COLLECTION = "regulations_v2"                    # name of the table inside the database

# Which handbook section is on which page (we know this by reading the PDF)
SECTIONS = {1: "Attendance", 2: "Internal Assessment", 3: "Examinations",
            4: "Fees", 5: "Library and Conduct"}

# The SAME embedding model must be used to build the index (here)
# and to search it later (Programs 2-5), so it is defined in one place.
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def open_index():
    """Open the saved index. Programs 2-5 call this instead of rebuilding."""
    # Without this check, a missing folder would silently give an EMPTY database,
    # and every search would return nothing. A clear message is better.
    if not os.path.exists(DB_DIR):
        raise SystemExit(f"Folder '{DB_DIR}' not found. "
                         "Run python program1_index_with_metadata.py first.")
    return Chroma(persist_directory=DB_DIR, embedding_function=embeddings,
                  collection_name=COLLECTION)


# ------------------------------------------------------------
# The code below runs ONLY when you run this file directly
# (python program1_index_with_metadata.py), NOT when another
# program imports open_index() from it.
# ------------------------------------------------------------
if __name__ == "__main__":
    # 1. Load the PDF: one Document per page
    docs = PyPDFLoader(PDF).load()

    # 2. Add our own labels to every page
    for d in docs:
        d.metadata["page_no"] = d.metadata["page"] + 1               # PyPDF counts from 0; humans from 1
        d.metadata["section"] = SECTIONS[d.metadata["page_no"]]      # section name for this page

    # 3. Split pages into chunks. Each chunk copies its page's metadata.
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    # 4. Embed the chunks and store them in a fresh database folder
    shutil.rmtree(DB_DIR, ignore_errors=True)    # start fresh: delete any old index
    vectordb = Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR,
                                     collection_name=COLLECTION)

    # Check: how many chunks, and what labels does the first chunk carry?
    print("Chunks:", len(chunks), "| example metadata:",
          chunks[0].metadata["section"], chunks[0].metadata["page_no"])
