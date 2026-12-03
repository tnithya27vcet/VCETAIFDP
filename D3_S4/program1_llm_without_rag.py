# ============================================================
# Program 1 (Step 0): The problem - asking the LLM WITHOUT RAG
# ------------------------------------------------------------
# Purpose : Show that an LLM alone can only GUESS answers to
#           college-specific questions, because it has never
#           seen our college handbook.
#
# We use the "openai/gpt-oss-120b" model running on Groq's
# cloud servers. Nothing is downloaded to your computer; your
# question is sent over the internet and the answer comes back.
#
# Before running:
#   1. Internet connection is required.
#   2. A file named  .env  in this folder with one line:
#         GROQ_API_KEY=your_key_here
#      (Get a free key from https://console.groq.com/keys)
#   3. Install libraries (once):
#         pip install -r requirements-session4.txt
#
# How to run (in a terminal, inside this folder):
#   python program1_llm_without_rag.py
#
# Expected output:
#   The model either GUESSES a common rule (usually 75%) or says
#   it does not know this college's rules. Either way it CANNOT
#   give the correct answer: our handbook says 80%.
#
# Teaching point:
#   The model is not lying on purpose. It predicts the most likely
#   answer from its training data, and our handbook was never in
#   that data. Remember this answer: Program 7 will get it right.
# ============================================================

from dotenv import load_dotenv          # reads the .env file
from langchain_groq import ChatGroq     # LangChain's easy wrapper for Groq models

# Read the .env file and put GROQ_API_KEY into the environment.
# ChatGroq automatically picks up GROQ_API_KEY from the environment.
load_dotenv()

# Name of the model on Groq (an open-source 120-billion-parameter model from OpenAI)
MODEL = "openai/gpt-oss-120b"

# temperature 0: the most factual and repeatable answers (best for RAG)
llm = ChatGroq(model=MODEL, temperature=0)

question = ("What is the minimum attendance required to write the end semester "
            "exam at Vellalar Engineering College?")

# We send ONLY the question - no document. The model must guess.
# .invoke() sends the question and waits for the reply;
# .content is the text of the reply.
answer = llm.invoke(question).content

print("Question:", question)
print("\nAnswer from the LLM (no RAG):")
print(answer)
print("\nCorrect answer from our handbook: 80% in each course (page 1)")
