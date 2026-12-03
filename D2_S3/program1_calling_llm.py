# ============================================================
# Program 1 (Demo 2): Calling the LLM from Python (Groq Cloud)
# ------------------------------------------------------------
# Purpose : Show the different ways to talk to an LLM
#           (Large Language Model), and the effect of
#           roles, streaming and temperature.
#
# We use the "openai/gpt-oss-120b" model running on Groq's
# cloud servers. Nothing is downloaded to your computer; your
# question is sent over the internet and the answer comes back.
#
# Before running:
#   1. Internet connection is required.
#   2. Create a file named  .env  in this folder with one line:
#         GROQ_API_KEY=your_key_here
#      (Get a free key from https://console.groq.com/keys)
#   3. Install libraries:
#         pip install requests langchain-groq python-dotenv
#
# How to run (in a terminal):
#   python program1_calling_llm.py
#
# Expected output:
#   A and B : a one-sentence definition of an operating system.
#   C       : exactly two sentences about normalisation, in a strict tone.
#   D       : five uses of AI, appearing word by word.
#   E       : at temperature 0 -> three identical or nearly identical titles,
#             at temperature 1.0 -> three different titles.
# ============================================================

import os                               # to read environment variables (our API key)
import requests                         # library to send HTTP (web) requests
from dotenv import load_dotenv          # reads the .env file
from langchain_groq import ChatGroq     # LangChain's easy wrapper for Groq models

# Read the .env file and put GROQ_API_KEY into the environment.
# ChatGroq automatically picks up GROQ_API_KEY from the environment.
load_dotenv()

# Name of the model on Groq (an open-source 120-billion-parameter model from OpenAI)
MODEL = "openai/gpt-oss-120b"


# ------------------------------------------------------------
# A. Raw API call
#    This is what LangChain and n8n do behind the scenes.
#    We send our question as JSON to Groq's web address, along
#    with our API key (to prove who we are). Groq sends back
#    the answer as JSON.
# ------------------------------------------------------------
print("========== A. Raw API call ==========")

r = requests.post(
    "https://api.groq.com/openai/v1/chat/completions",  # Groq's chat API address
    headers={
        # The API key is sent in the "Authorization" header as "Bearer <key>"
        "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}",
    },
    json={
        "model": MODEL,                 # which model should answer
        "messages": [                   # the conversation so far (only one message here)
            {"role": "user", "content": "What is an operating system? One sentence."}
        ],
    },
)
r.raise_for_status()                    # stop with a clear error if the request failed

# The response is JSON like:
#   {"choices": [ {"message": {"role": "assistant", "content": "..."}} ], ...}
# "choices" is a list; we take the first one [0], then its message text.
print(r.json()["choices"][0]["message"]["content"])


# ------------------------------------------------------------
# B. The same call using LangChain (used from Session 4 onwards)
#    LangChain hides the URL, key and JSON details. We just create
#    a model object and call .invoke() with our question.
# ------------------------------------------------------------
print("\n========== B. Same call with LangChain ==========")

# temperature controls randomness: low value (0.2) = focused, consistent answers
llm = ChatGroq(model=MODEL, temperature=0.2)

# .invoke() sends the question and waits for the full answer.
# The answer is a message object; .content gives the text.
print(llm.invoke("What is an operating system? One sentence.").content)


# ------------------------------------------------------------
# C. System and user roles
#    system -> rules for HOW the model should behave
#              (personality, tone, length)
#    user   -> the actual question
# ------------------------------------------------------------
print("\n========== C. System and user roles ==========")

messages = [
    ("system", "You are a strict DBMS professor. Answer in exactly 2 sentences."),  # behaviour rules
    ("user", "What is normalisation?"),                                              # the question
]
print(llm.invoke(messages).content)


# ------------------------------------------------------------
# D. Streaming: print the answer piece by piece
#    Instead of waiting for the whole answer, .stream() gives
#    small pieces (tokens) as soon as they are generated.
#    This is how ChatGPT-style apps show text "typing" live.
# ------------------------------------------------------------
print("\n========== D. Streaming ==========")

for chunk in llm.stream("List 5 uses of AI in engineering colleges."):
    # end=""      -> do not go to a new line after each piece
    # flush=True  -> show the piece on screen immediately
    print(chunk.content, end="", flush=True)
print()  # move to a new line after the streamed answer finishes


# ------------------------------------------------------------
# E. Temperature: same prompt, 3 runs at each setting
#    temperature 0   -> always picks the most likely words
#                       (same or nearly the same answer every time)
#    temperature 1.0 -> more random, more creative
#                       (different answer every time)
# ------------------------------------------------------------
print("\n========== E. Temperature ==========")

prompt = "Give a one-line catchy title for a workshop on AI."

for t in [0, 1.0]:                                  # try two temperature values
    llm_t = ChatGroq(model=MODEL, temperature=t)    # new model object with this temperature
    print(f"\nTemperature {t}:")
    for _ in range(3):                              # ask the same question 3 times
        # .strip() removes extra spaces / new lines at the start and end
        print("  -", llm_t.invoke(prompt).content.strip())

# ------------------------------------------------------------
# Teaching point:
#   For RAG and agents we use a LOW temperature (0 - 0.2),
#   because we want the same correct answer every time.
# ------------------------------------------------------------
