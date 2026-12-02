"""
============================================================
Program 6 (Task 4 bonus): FAQ bot web interface with Gradio
FDP Session 2: NLP and Transformers
============================================================

WHAT THIS PROGRAM DOES
    Turns the semantic FAQ matcher (from Program 5) into a simple
    web page: a text box for the question and a box for the answer.
    This file is complete by itself; it repeats the FAQ data and the
    matcher functions so it can run on its own.

HOW TO RUN
    python 06_faq_gradio_app.py

EXPECTED OUTPUT
    A link such as  http://127.0.0.1:7860
    Open it in a browser and type questions.

TIPS
    - The program keeps running while the web page is open.
      To stop it, press Ctrl + C in the terminal.
    - To let colleagues on the same network open it, change the last
      line to  .launch(server_name="0.0.0.0")  and share your
      system's IP address (e.g. http://192.168.1.25:7860).
============================================================
"""

import gradio as gr                    # builds simple web pages for Python functions
from sentence_transformers import SentenceTransformer, util


# ---------- Step 1: The FAQ knowledge base (same as Program 5) ----------
# Each item is a (question, answer) pair.
faqs = [
    ("What are the college working hours?",          "The college works from 9:00 am to 4:30 pm, Monday to Saturday."),
    ("How can I apply for leave?",                    "Submit the leave form to your HoD at least one day in advance."),
    ("When is the last date to pay tuition fees?",    "Tuition fees must be paid before 15 December."),
    ("Where is the computer lab located?",           "The computer lab is on the second floor of Block B."),
    ("What is the minimum attendance required?",      "Students need at least 75% attendance to write the semester exam."),
    ("How do I get a bonafide certificate?",          "Apply at the college office; it is issued within two working days."),
    ("When do semester exams start?",                 "Semester theory exams start on 12 January."),
    ("Is there a bus facility?",                      "Yes, college buses run on 15 routes across Erode district."),
    ("How do I reset my college email password?",     "Contact the IT help desk in Block A, room 104."),
    ("What are the library timings?",                 "The library is open from 8:30 am to 6:00 pm on working days."),
]


# ---------- Step 2: Load the model and embed the FAQ questions once ----------
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
questions = [q for q, a in faqs]                              # only the questions
faq_emb = model.encode(questions, convert_to_tensor=True)    # shape: (10, 384)


# ---------- Step 3: The matcher functions (same as Program 5) ----------
def answer(query):
    """Return (matched question, its answer, similarity score) for a user query."""
    query_emb = model.encode(query, convert_to_tensor=True)   # embed the user's question
    scores = util.cos_sim(query_emb, faq_emb)[0]              # similarity to each FAQ question
    best = int(scores.argmax())                               # position of the highest score
    return faqs[best][0], faqs[best][1], float(scores[best])


def answer_safe(query, threshold=0.3):
    """Refuse politely when no FAQ is similar enough. Returns (reply, score)."""
    q, a, s = answer(query)
    if s < threshold:                  # not similar enough -> do not guess
        return "Sorry, I don't know. Please contact the college office.", s
    return a, s


# ---------- Step 4: The function Gradio calls for every question ----------
def faq_bot(question):
    reply, score = answer_safe(question)
    # Show the similarity score too, so learners can see how confident the match is
    return f"{reply}\n\n(similarity: {score:.2f})"


# ---------- Step 5: Build and launch the web page ----------
# fn      = the Python function to run
# inputs  = one text box where the user types a question
# outputs = one text box where the answer is shown
demo = gr.Interface(fn=faq_bot,
                    inputs=gr.Textbox(label="Ask a question"),
                    outputs=gr.Textbox(label="Answer"),
                    title="Department FAQ Bot")

demo.launch()                          # starts a local web server and prints the link
