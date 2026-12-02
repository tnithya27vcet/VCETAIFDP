"""
============================================================
Program 5 (Task): Semantic FAQ matcher
FDP Session 2: NLP and Transformers
============================================================

GOAL
    Build a department FAQ bot that understands questions by
    MEANING, not just by matching words.

THIS PROGRAM HAS FOUR PARTS
    Part 1 (Starter data) : 10 department FAQs
    Part 2 (Task 1)       : build the semantic FAQ matcher
    Part 3 (Task 2)       : handle out-of-scope questions politely
    Part 4 (Task 3)       : a simple keyword matcher, for comparison

HOW TO RUN
    python 05_faq_matcher.py

    (Task 4, the web interface, is in 06_faq_gradio_app.py)
============================================================
"""

import string                                            # list of punctuation characters (Part 4)
from sentence_transformers import SentenceTransformer, util


# ==========================================================
# Part 1: Starter data - 10 department FAQs
# ----------------------------------------------------------
# A Python list of 10 (question, answer) pairs.
# Each pair is a tuple:
#     faqs[0][0] -> the first question
#     faqs[0][1] -> the first answer
# This is the "knowledge base" our matcher searches.
# Tip: replace these with real FAQs from your own department.
# ==========================================================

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


# ==========================================================
# Part 2 (Task 1): Build the semantic FAQ matcher
# ----------------------------------------------------------
# Idea:
#   1. Embed all 10 FAQ questions ONCE and keep the vectors
#      (faster than re-embedding them for every user query).
#   2. For a user query: embed it, compare it with every FAQ
#      question, and pick the most similar one.
#
# Expected output: five lines, all matched correctly.
#   Query                                       Matched FAQ            Approx. score
#   What time does college open?                Working hours          about 0.66
#   I need my fees deadline                     Tuition fees date      about 0.55
#   How much attendance should a student have?  Minimum attendance     about 0.80
#   Is transport available for students?        Bus facility           about 0.55
#   I forgot my mail login                      Reset email password   about 0.63
#
# Key point: the last two share NO words with their FAQ
# (transport vs. bus, mail login vs. email password),
# yet they still match with good scores.
# That is semantic search: it matches meaning, not words.
# ==========================================================

print("=" * 60)
print("TASK 1: SEMANTIC FAQ MATCHER")
print("=" * 60)

# Load the embedding model (each sentence -> 384 numbers)
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Take only the questions from the (question, answer) pairs
questions = [q for q, a in faqs]

# Embed all FAQ questions once. Shape: (10, 384)
faq_emb = model.encode(questions, convert_to_tensor=True)


def answer(query):
    """Return (matched question, its answer, similarity score) for a user query."""
    query_emb = model.encode(query, convert_to_tensor=True)   # embed the user's question
    scores = util.cos_sim(query_emb, faq_emb)[0]              # similarity to each of the 10 FAQ questions
    best = int(scores.argmax())                               # position of the highest score
    return faqs[best][0], faqs[best][1], float(scores[best])


# Five test queries, deliberately worded DIFFERENTLY from the FAQs
tests = [
    "What time does college open?",
    "I need my fees deadline",
    "How much attendance should a student have?",
    "Is transport available for students?",
    "I forgot my mail login",
]

for t in tests:
    q, a, s = answer(t)                   # q = matched question, a = answer, s = score
    print(f"{s:.2f} | {t}  ->  {q}")


# ==========================================================
# Part 3 (Task 2): Handle out-of-scope questions
# ----------------------------------------------------------
# Problem: answer() ALWAYS returns some FAQ, even for a question
# that has nothing to do with college (for example, cricket).
#
# Fix: if the best similarity score is below a THRESHOLD (0.3),
# return a polite "I don't know" message instead of guessing.
#
# Expected output:
#   1. answer(...)      for cricket -> an unrelated FAQ with a low score (about 0.0 - 0.15)
#   2. answer_safe(...) for cricket -> the polite fallback message
#   3. answer_safe(...) for "I forgot my mail login" -> still the real answer
#
# Key point: the threshold is a trade-off.
#   Too high (e.g. 0.6) -> genuine questions in different words get rejected.
#   Too low             -> unrelated questions get wrong answers.
# RAG systems face the same tuning choice (Session 5).
# ==========================================================

print()
print("=" * 60)
print("TASK 2: OUT-OF-SCOPE QUESTIONS")
print("=" * 60)


def answer_safe(query, threshold=0.3):
    """Like answer(), but refuses politely when no FAQ is similar enough.
    Returns (reply text, similarity score)."""
    q, a, s = answer(query)            # best match and its similarity score
    if s < threshold:                  # not similar enough -> do not guess
        return "Sorry, I don't know. Please contact the college office.", s
    return a, s


print(answer("Who won the cricket match yesterday?"))       # wrong FAQ, low score
print(answer_safe("Who won the cricket match yesterday?"))  # polite fallback
print(answer_safe("I forgot my mail login"))                # still answered


# ==========================================================
# Part 4 (Task 3): Simple keyword matcher, for comparison
# ----------------------------------------------------------
# This is the "old" way: no AI, just count shared words.
#   1. Lowercase the text and remove punctuation.
#   2. Remove common "stop words" (what, is, the ...).
#   3. Pick the FAQ question that shares the most words
#      with the user's query.
#
# Expected output:
#   Query                                       Keyword result        Correct?
#   What time does college open?                Working hours         Yes, but only by luck
#   I need my fees deadline                     Tuition fees          Yes
#   How much attendance should a student have?  Minimum attendance    Yes
#   Is transport available for students?        No match              NO
#   I forgot my mail login                      No match              NO
#
# Key point: keyword search fails when people use synonyms
# (transport vs. bus, mail login vs. email password).
# Query 1 was a tie: "college" also appears in the email-password
# FAQ, and the working-hours FAQ won only because it comes first.
# ==========================================================

print()
print("=" * 60)
print("TASK 3: KEYWORD MATCHER (for comparison)")
print("=" * 60)

# Common words that carry little meaning; ignored when comparing
STOP = {"what", "is", "the", "a", "an", "do", "i", "how", "when", "where", "are",
        "to", "my", "for", "can", "there", "does", "should", "have", "of"}


def words(text):
    """Lowercase, remove punctuation, split into words, and drop stop words.
    Returns a SET of words, e.g. "Is there a bus facility?" -> {"bus", "facility"}"""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return {w for w in text.split() if w not in STOP}


def keyword_answer(query):
    """Pick the FAQ question sharing the most words with the query.
    Returns (matched question, number of shared words)."""
    q = words(query)

    # For each FAQ question, count the shared words.
    # "q & words(fq)" is set intersection = words present in both.
    overlaps = [len(q & words(fq)) for fq, _ in faqs]

    # Position of the FAQ with the most shared words.
    # If two FAQs tie, max() keeps the first one.
    best = max(range(len(faqs)), key=lambda i: overlaps[i])

    if overlaps[best] == 0:            # no shared words at all
        return "No match", 0
    return faqs[best][0], overlaps[best]


for t in tests:
    print(t, "->", keyword_answer(t))
