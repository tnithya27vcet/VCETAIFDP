# ============================================================
# rag_app.py : Academic Regulations Assistant (RAG web app)
# ------------------------------------------------------------
# Purpose : The complete RAG system from Programs 2-7, inside a
#           simple web page. Students type a question in the
#           browser and get an answer with the source page numbers.
#
# Models used:
#   - LLM        : openai/gpt-oss-120b on Groq Cloud (needs GROQ_API_KEY)
#   - Embeddings : all-MiniLM-L6-v2 on your computer (same as Session 2)
#
# Before running:
#   - Vellalar_Academic_Regulations_Sample.pdf must be in this folder.
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#   - pip install -r requirements-session4.txt
#
# How to run:
#   python rag_app.py
#   Then open  http://127.0.0.1:7860  in a browser.
#   To stop the app, press  Ctrl + C  in the terminal.
#
# Note: the index is built only if the "chroma_regulations" folder
#       does not exist. Delete that folder whenever the PDF changes.
# ============================================================

import os
import gradio as gr                              # library to build a simple web UI in Python
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()                                    # loads GROQ_API_KEY from the .env file

MODEL = "openai/gpt-oss-120b"
PDF = "Vellalar_Academic_Regulations_Sample.pdf"
DB_DIR = "chroma_regulations"

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = ChatGroq(model=MODEL, temperature=0)       # temperature 0: factual answers

# ---------- Indexing (only if there is no saved index yet) ----------
if os.path.exists(DB_DIR):
    # The index already exists on disk: just open it
    vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embeddings,
                      collection_name="regulations")
else:
    # First run: load -> chunk -> embed -> store
    docs = PyPDFLoader(PDF).load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)
    vectordb = Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR,
                                     collection_name="regulations")

retriever = vectordb.as_retriever(search_kwargs={"k": 4})   # top 4 chunks per question

# ---------- Query ----------
prompt = ChatPromptTemplate.from_template("""You are a helpful assistant for Vellalar Engineering College.
Answer the question using ONLY the context below.
If the answer is not in the context, say: "I could not find this in the documents."
Keep the answer short.

Context:
{context}

Question: {question}
Answer:""")


def rag_answer(question):
    """Called by Gradio every time the user submits a question."""
    docs = retriever.invoke(question)                                      # 1. retrieve
    context = "\n\n".join(f"[Page {d.metadata['page'] + 1}] {d.page_content}" for d in docs)
    answer = llm.invoke(prompt.format(context=context, question=question)).content   # 2. generate
    pages = ", ".join(str(p) for p in sorted({d.metadata["page"] + 1 for d in docs}))
    return f"{answer}\n\nRetrieved from page(s): {pages}"


# ---------- Web page ----------
# gr.Interface builds a page with one input box, one output box and example questions
gr.Interface(fn=rag_answer,
             inputs=gr.Textbox(label="Ask about the academic regulations"),
             outputs=gr.Textbox(label="Answer", lines=8),
             title="Academic Regulations Assistant (RAG)",
             examples=["What is the minimum attendance?",
                       "When is the tuition fee due?",
                       "How many books can I borrow from the library?"]).launch()
