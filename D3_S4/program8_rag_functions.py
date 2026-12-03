# ============================================================
# Program 8 (Task 1 answer): Reusable build_index() and ask()
# ------------------------------------------------------------
# Purpose : Wrap the whole RAG pipeline (Programs 2-7) into two
#           functions that work for ANY PDF or set of PDFs.
#
#   build_index(pdf_paths, db_dir, chunk_size, chunk_overlap)
#       Indexing phase: loads the PDFs -> chunks -> embeds ->
#       saves a NEW ChromaDB index in db_dir. Returns the database.
#
#   ask(db, question, k)
#       Query phase: retrieves k chunks -> asks the LLM -> returns
#       the answer and a list of (file name, page) sources.
#
# Programs 9 and 10 IMPORT these two functions from this file:
#       from program8_rag_functions import build_index, ask
#
# Before running:
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#
# How to run (Task 1 demo):
#   python program8_rag_functions.py
#   -> builds an index of the sample handbook and answers one question.
#   To use YOUR own PDF, change MY_PDF and MY_QUESTION at the bottom.
#
# Expected output:
#   5 pages -> 15 chunks -> saved in chroma_my_notes
#   The answer, then its (file name, page) sources.
# ============================================================

import shutil
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()                                    # loads GROQ_API_KEY from the .env file

MODEL = "openai/gpt-oss-120b"

# Created once, shared by both functions
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = ChatGroq(model=MODEL, temperature=0)


# ------------------------------------------------------------
# Indexing phase for any list of PDFs: load -> chunk -> embed -> store
# ------------------------------------------------------------
def build_index(pdf_paths, db_dir, chunk_size=500, chunk_overlap=50):
    """Build a new ChromaDB index from a list of PDF files and return it."""
    if not pdf_paths:                                        # empty list -> nothing to index
        raise ValueError("No PDF files given to build_index().")

    # 1. Load every PDF, page by page, into ONE list of Documents
    docs = []
    for path in pdf_paths:
        docs.extend(PyPDFLoader(path).load())                # extend = add all pages of this PDF

    # 2. Split all pages into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)

    # 3 + 4. Embed the chunks and store them in a fresh database folder
    shutil.rmtree(db_dir, ignore_errors=True)                # remove any old index in this folder
    db = Chroma.from_documents(chunks, embeddings, persist_directory=db_dir,
                               collection_name="docs")

    print(f"{len(docs)} pages -> {len(chunks)} chunks -> saved in {db_dir}")
    return db


# The RAG prompt (general version, not tied to one college)
prompt = ChatPromptTemplate.from_template("""Answer the question using ONLY the context below.
If the answer is not in the context, say: "I could not find this in the documents."
Keep the answer short.

Context:
{context}

Question: {question}
Answer:""")


# ------------------------------------------------------------
# Query phase: retrieve -> prompt -> answer, plus (file, page) sources
# ------------------------------------------------------------
def ask(db, question, k=4):                     # k = 4 chunks (see Program 6 for why)
    """Answer a question from the given database. Returns (answer, sources)."""
    # 1. Retrieve the k most relevant chunks
    docs = db.as_retriever(search_kwargs={"k": k}).invoke(question)

    # 2. Join the chunk texts into one context
    context = "\n\n".join(d.page_content for d in docs)

    # 3. Ask the LLM, using the RAG prompt
    answer = llm.invoke(prompt.format(context=context, question=question)).content

    # Sources: a sorted list of unique (file name, page) pairs.
    # metadata["source"] holds the full path, e.g. "docs/notes.pdf" or "docs\notes.pdf".
    # We keep only the file name, splitting on "/" (Linux/Mac) and "\" (Windows).
    sources = sorted({(d.metadata["source"].split("/")[-1].split("\\")[-1],
                       d.metadata["page"] + 1) for d in docs})
    return answer, sources


# ------------------------------------------------------------
# Task 1 demo. This part runs ONLY when you run this file directly
# (python program8_rag_functions.py), NOT when Programs 9 and 10
# import the functions above.
# ------------------------------------------------------------
if __name__ == "__main__":
    MY_PDF = "Vellalar_Academic_Regulations_Sample.pdf"     # change to your own PDF, e.g. "my_notes.pdf"
    MY_QUESTION = "When is the tuition fee due?"             # change to your own question

    my_db = build_index([MY_PDF], "chroma_my_notes")
    answer, sources = ask(my_db, MY_QUESTION)

    print("\nQ:", MY_QUESTION)
    print("A:", answer)
    for file, page in sources:                               # each source is a (file name, page) pair
        print(f"  source: {file}, page {page}")
