# ============================================================
# Program 7 (Step 6): Generate a grounded answer - complete RAG
# ------------------------------------------------------------
# Purpose : Combine RETRIEVAL (Program 6) with the LLM (Program 1).
#           This is the complete QUERY phase of RAG:
#               question -> retrieve chunks -> build prompt -> LLM -> answer
#
# The RAG prompt tells the LLM to answer ONLY from the retrieved
# text, and to say "I could not find this in the documents." when
# the answer is not there. This stops the model from guessing.
#
# Before running:
#   - Run Program 5 first, so the "chroma_regulations" folder exists.
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#
# How to run:
#   python program7_rag_answer.py
#
# Expected answers (from the handbook):
#   Question               Correct answer                                        Page
#   Minimum attendance     80% in each course                                    1
#   Internal marks split   CAT 1: 15, CAT 2: 15, assignments: 5, attendance: 5   2
#   Revaluation            Rs. 400 per course, within 7 days of results          3
#   Late tuition fee       Rs. 100 per day, up to Rs. 1,500                      4
#   Principal's name       "I could not find this in the documents."             -
#
# Teaching point:
#   Compare the attendance answer with Program 1. Same model, now
#   correct, because it READ the handbook before answering.
# ============================================================

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()                                    # loads GROQ_API_KEY from the .env file

MODEL = "openai/gpt-oss-120b"                    # LLM on Groq Cloud
DB_DIR = "chroma_regulations"

if not os.path.exists(DB_DIR):
    raise SystemExit(f"Folder '{DB_DIR}' not found. Run program5_store_in_chromadb.py first.")

# ---------- The two models ----------
llm = ChatGroq(model=MODEL, temperature=0)       # temperature 0: factual, repeatable answers
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# ---------- Open the saved vector database (from Program 5) ----------
vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embeddings,
                  collection_name="regulations")

# A retriever is a simple "search object": give it a question,
# it returns the top k chunks. Here k = 4 (see Program 6 for why).
retriever = vectordb.as_retriever(search_kwargs={"k": 4})

# ---------- The RAG prompt ----------
# {context} and {question} are placeholders, filled in for every question.
prompt = ChatPromptTemplate.from_template("""You are a helpful assistant for Vellalar Engineering College.
Answer the question using ONLY the context below.
If the answer is not in the context, say: "I could not find this in the documents."
Keep the answer short.

Context:
{context}

Question: {question}
Answer:""")


def ask(question):
    """Answer one question with RAG. Returns (answer, list of page numbers)."""
    # 1. RETRIEVE: find the 4 most relevant chunks
    docs = retriever.invoke(question)

    # 2. AUGMENT: join the chunks into one block of text, each labelled
    #    with its page number, e.g. "[Page 1] Students must have ..."
    context = "\n\n".join(f"[Page {d.metadata['page'] + 1}] {d.page_content}" for d in docs)

    # 3. GENERATE: fill the prompt and send it to the LLM
    answer = llm.invoke(prompt.format(context=context, question=question)).content

    # Unique page numbers of the retrieved chunks, sorted, for display
    pages = sorted({d.metadata["page"] + 1 for d in docs})
    return answer, pages


# Four questions that ARE answered in the handbook, and one that is NOT
questions = ["What is the minimum attendance required to write the exam?",
             "How are the 40 internal marks split?",
             "What is the revaluation fee and the deadline to apply?",
             "What is the late fee if I pay tuition after the due date?",
             "Who is the principal of the college?"]

for q in questions:
    answer, pages = ask(q)
    print(f"Q: {q}\nA: {answer}\n   (retrieved pages: {pages})\n")
