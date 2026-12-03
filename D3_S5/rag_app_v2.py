# ============================================================
# rag_app_v2.py : Improved Academic Regulations Assistant (web app)
# ------------------------------------------------------------
# Purpose : The improved RAG system from Programs 1-4, inside a
#           simple web page. Compared with Session 4's rag_app.py,
#           it adds:
#             - a "Search in" section filter      (Program 2)
#             - cross-encoder re-ranking          (Program 3)
#             - a "not found" guard               (Program 4)
#             - [n] citations with section + page (Program 4)
#
# Models used:
#   - LLM        : openai/gpt-oss-120b on Groq Cloud (needs GROQ_API_KEY)
#   - Embeddings : all-MiniLM-L6-v2 on your computer
#   - Re-ranker  : cross-encoder/ms-marco-MiniLM-L-6-v2 on your computer
#
# Before running:
#   - Vellalar_Academic_Regulations_Sample.pdf must be in this folder.
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#   - pip install -r requirements-session5.txt
#
# How to run:
#   python rag_app_v2.py
#   Then open  http://127.0.0.1:7860  in a browser.
#   To stop the app, press  Ctrl + C  in the terminal.
#
# Note: the index is built only if the "chroma_regulations_v2" folder
#       does not exist. Delete that folder whenever the PDF changes.
# ============================================================

import os
import gradio as gr                              # library to build a simple web UI in Python
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()                                    # loads GROQ_API_KEY from the .env file

MODEL = "openai/gpt-oss-120b"
PDF = "Vellalar_Academic_Regulations_Sample.pdf"
DB_DIR = "chroma_regulations_v2"
SECTIONS = {1: "Attendance", 2: "Internal Assessment", 3: "Examinations",
            4: "Fees", 5: "Library and Conduct"}
NOT_FOUND = "I could not find this in the documents."
THRESHOLD = 0.0                                  # tune on your own test questions (Program 5)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = ChatGroq(model=MODEL, temperature=0)       # temperature 0: factual answers
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# ---------- Indexing (only if there is no saved index yet) ----------
if os.path.exists(DB_DIR):
    # The index already exists on disk (e.g. built by Program 1): just open it
    vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embeddings,
                      collection_name="regulations_v2")
else:
    # First run: load -> add labels -> chunk -> embed -> store (same as Program 1)
    docs = PyPDFLoader(PDF).load()
    for d in docs:
        d.metadata["page_no"] = d.metadata["page"] + 1
        d.metadata["section"] = SECTIONS.get(d.metadata["page_no"], "Other")   # "Other" if the PDF grows
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)
    vectordb = Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR,
                                     collection_name="regulations_v2")

# ---------- Query ----------
CITE_PROMPT = ChatPromptTemplate.from_template("""You are a helpful assistant for Vellalar Engineering College.
Answer using ONLY the numbered sources below.
After each fact, write the source number in square brackets, for example [1].
If the answer is not in the sources, say: "I could not find this in the documents."
Keep the answer short.

Sources:
{context}

Question: {question}
Answer:""")


def retrieve(question, k_fetch=10, k_keep=3, section=None):
    """Fetch 10 chunks with embeddings, re-rank with the cross-encoder, keep the best 3."""
    kwargs = {"k": k_fetch}
    if section:                                                  # optional section filter
        kwargs["filter"] = {"section": section}
    candidates = vectordb.similarity_search(question, **kwargs)
    if not candidates:
        return []
    scores = reranker.predict([(question, c.page_content) for c in candidates])
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)   # best first
    return ranked[:k_keep]


def answer(question, section):
    """Called by Gradio every time the user submits a question."""
    section = None if section == "All sections" else section     # "All sections" = no filter
    ranked = retrieve(question, section=section)

    # Guard: stop BEFORE calling the LLM if nothing relevant was found
    if not ranked or ranked[0][1] < THRESHOLD:
        return NOT_FOUND

    # Number the chunks [1], [2], [3] and ask the LLM
    context = "\n\n".join(f"[{i}] {doc.page_content}" for i, (doc, _) in enumerate(ranked, 1))
    reply = llm.invoke(CITE_PROMPT.format(context=context, question=question)).content

    # Show only the sources the LLM actually cited (or all, if it cited none)
    sources = [f"[{i}] {doc.metadata['section']}, page {doc.metadata['page_no']}"
               for i, (doc, _) in enumerate(ranked, 1)]
    cited = [s for i, s in enumerate(sources, 1) if f"[{i}]" in reply] or sources
    return reply + "\n\nSources:\n" + "\n".join(cited)


# ---------- Web page ----------
# Two inputs (question box + section dropdown), one output box, and example questions.
# Discussion point: "What is the fee?" in Examinations returns "not found" (tested).
# The question is so vague that even the best chunk scores about -1.8, below
# THRESHOLD = 0.0. Ask "What is the photocopy fee?" instead (score about +6.6),
# or lower THRESHOLD and re-run Program 5 to see what it costs.
gr.Interface(fn=answer,
             inputs=[gr.Textbox(label="Ask about the academic regulations"),
                     gr.Dropdown(["All sections"] + list(SECTIONS.values()),
                                 value="All sections", label="Search in")],
             outputs=gr.Textbox(label="Answer with sources", lines=10),
             title="Academic Regulations Assistant v2 (RAG with citations)",
             examples=[["What is the revaluation fee?", "All sections"],
                       ["What is the fee?", "Examinations"],
                       ["Who is the principal?", "All sections"]]).launch()
