# ============================================================
# Program 5 (Step 4): Store the chunks in ChromaDB
# ------------------------------------------------------------
# Purpose : Build the searchable VECTOR DATABASE. This is the
#           end of the INDEXING phase of RAG:
#               load PDF -> split into chunks -> embed -> store
#
# ChromaDB stores, for every chunk:
#   - its vector (from the embedding model)
#   - its text
#   - its metadata (file name and page number)
#
# The database is saved to the folder "chroma_regulations", so
# this indexing work is done ONCE and reused by Programs 6 and 7.
#
# Before running:
#   - Vellalar_Academic_Regulations_Sample.pdf must be in this folder.
#   - No Groq API key is needed (embeddings run on your computer).
#
# How to run:
#   python program5_store_in_chromadb.py
#
# Expected output:
#   Pages loaded: 5
#   Chunks created: 15
#   Chunks stored: 15
#   A new folder "chroma_regulations" appears in this folder.
#
# Run this program again whenever the PDF changes.
# ============================================================

import shutil                                    # file and folder operations (used to delete old index)
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma              # LangChain's connector for ChromaDB

PDF = "Vellalar_Academic_Regulations_Sample.pdf"
DB_DIR = "chroma_regulations"                    # folder where the index is saved

# ---------- Step 1: load the PDF (Program 2) ----------
docs = PyPDFLoader(PDF).load()
print("Pages loaded:", len(docs))

# ---------- Step 2: split into chunks (Program 3) ----------
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
print("Chunks created:", len(chunks))

# ---------- Step 3: the embedding model (Program 4) ----------
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# ---------- Step 4: store everything in ChromaDB ----------
# Delete any old index first. Without this line, running the program
# twice would store every chunk twice.
shutil.rmtree(DB_DIR, ignore_errors=True)

# from_documents() embeds EVERY chunk, then saves vector + text + metadata
vectordb = Chroma.from_documents(
    documents=chunks,                  # the 15 chunks
    embedding=embeddings,              # model used to turn each chunk into a vector
    persist_directory=DB_DIR,          # save the database to this folder on disk
    collection_name="regulations",     # a name for this set of chunks (like a table name)
)

# _collection.count() asks ChromaDB how many chunks it now holds
print("Chunks stored:", vectordb._collection.count())
print(f"Index saved in the folder: {DB_DIR}")
