# ============================================================
# Program 5 (Task 3 answer): MCQ generator with JSON output
#                            (Groq Cloud)
# ------------------------------------------------------------
# Purpose : Get STRUCTURED, machine-readable output from an LLM
#           (as JSON) and VALIDATE it in code before using it.
#
# How it works:
#   generate_mcqs(topic, n) -> asks the LLM for n MCQs in JSON,
#                              showing the exact JSON shape in the prompt
#   parse_mcqs(text)        -> reads the JSON and keeps only
#                              well-formed questions
#   The loop at the end     -> prints each question in exam format
#
# Before running:
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#   - pip install langchain-groq python-dotenv
#
# How to run:
#   python program5_mcq_generator.py
#
# Expected output: 3 numbered MCQs on "TCP vs UDP", each with
#                  4 options (a-d) and the answer.
#
# Teaching points:
#   - JSON mode guarantees valid JSON SYNTAX, but not the exact
#     STRUCTURE we want. Showing the structure in the prompt AND
#     checking it in code makes the program reliable.
#   - Always review AI-generated questions: models sometimes
#     mark the wrong option as correct.
# ============================================================

import json                             # to convert JSON text into Python objects
from dotenv import load_dotenv          # reads the .env file
from langchain_groq import ChatGroq

load_dotenv()                           # loads GROQ_API_KEY from the .env file

MODEL = "openai/gpt-oss-120b"           # model name on Groq

# response_format json_object -> Groq's "JSON mode": the reply must be valid JSON
#                                (the prompt must contain the word "JSON")
# temperature 0.2             -> mostly consistent, with a little variety in questions
llm_json = ChatGroq(
    model=MODEL,
    temperature=0.2,
    model_kwargs={"response_format": {"type": "json_object"}},
)


def parse_mcqs(text):
    """Convert the model's JSON reply into a clean list of MCQs.

    Models may return the list in different shapes, for example:
      {"mcqs": [ ... ]}          <- the shape we asked for
      {"questions": [ ... ]}     <- the list under some other key
      [ ... ]                    <- a bare list
    This function handles all three, and keeps only questions that have
    "question", "options" (a list of exactly 4) and "answer".
    """
    data = json.loads(text)             # JSON text -> Python object (dict or list)

    if isinstance(data, dict):          # the reply is a dictionary, e.g. {"mcqs": [...]}
        # Use "mcqs" if present; otherwise take the FIRST value that is a list.
        # next(..., []) returns [] (empty list) if no list is found at all.
        data = data.get("mcqs") or next((v for v in data.values() if isinstance(v, list)), [])

    clean = []
    for q in data:                      # check every question one by one
        # Keep the question only if:
        #   - it is a dictionary
        #   - it has all three keys: question, options, answer
        #     ( {...} <= q.keys() means "this set is contained in the keys" )
        #   - options is a list with exactly 4 items
        if isinstance(q, dict) and {"question", "options", "answer"} <= q.keys() \
                and isinstance(q["options"], list) and len(q["options"]) == 4:
            clean.append(q)
    return clean


def generate_mcqs(topic, n=3):
    """Ask the LLM for n MCQs on the given topic and return a clean list."""
    # In an f-string, { } is used for variables like {n} and {topic}.
    # To print a real curly brace (needed for the JSON example) we write {{ or }}.
    prompt = f"""Create {n} multiple-choice questions on "{topic}" for engineering students.
Return JSON only, in exactly this shape:
{{"mcqs": [{{"question": "...", "options": ["...", "...", "...", "..."], "answer": "..."}}]}}
The answer must be the full text of the correct option."""

    reply = llm_json.invoke(prompt)     # send the prompt to the LLM
    return parse_mcqs(reply.content)    # validate and clean the JSON reply


# ------------------------------------------------------------
# Print the questions in exam format
# ------------------------------------------------------------
mcqs = generate_mcqs("TCP vs UDP", 3)

if not mcqs:                            # nothing valid came back
    print("No valid MCQs were returned. Please run the program again.")

# enumerate(..., 1) gives numbers starting from 1: (1, q1), (2, q2), ...
for i, q in enumerate(mcqs, 1):
    print(f"Q{i}. {q['question']}")
    # zip pairs each letter with an option: ("a", opt1), ("b", opt2), ...
    for letter, opt in zip("abcd", q["options"]):
        print(f"   {letter}) {opt}")
    print(f"   Answer: {q['answer']}\n")
