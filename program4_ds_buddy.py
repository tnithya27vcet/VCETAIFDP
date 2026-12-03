# ============================================================
# Program 4 (Task 2 answer): DS-Buddy, a Data Structures
#                            teaching assistant (Groq Cloud)
# ------------------------------------------------------------
# Purpose : The same chatbot as Program 3, but controlled by a
#           DETAILED system prompt that makes it a subject expert.
#
# The system prompt:
#   1. Fixes a teaching style: analogy first, then a short code example.
#   2. Limits answers to 150 words.
#   3. Refuses questions outside Data Structures with a fixed message.
#   4. Tells the bot not to guess college-specific details.
#
# Before running:
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#   - pip install gradio langchain-groq python-dotenv
#
# How to run:
#   python program4_ds_buddy.py
#   Open the link shown (e.g. http://127.0.0.1:7860) in a browser.
#   Press Ctrl + C in the terminal to stop.
#
# Test in the browser and expect:
#   What is a stack?"                    -> analogy (stack of plates), then push/pop example
#   "Give one more example."              -> a new example (memory works)
#   "Who won the IPL in 2020?"            -> the refusal message
#                                            (models sometimes answer anyway:
#                                             system prompts GUIDE, they do not GUARANTEE)
#   "How many units are in our syllabus?" -> should say it does not know
#                                            (if it invents a number, that is hallucination)
# ============================================================

import gradio as gr          "           # library to build a simple web UI in Python
from dotenv import load_dotenv          # reads the .env file
from langchain_groq import ChatGroq

load_dotenv()                           # loads GROQ_API_KEY from the .env file

MODEL = "openai/gpt-oss-120b"           # model name on Groq

# temperature 0.3: accurate explanations, but analogies can vary slightly
llm = ChatGroq(model=MODEL, temperature=0.3)

# Detailed system prompt. It covers:
#   identity (DS-Buddy), audience (2nd-year CSE), style (analogy + code),
#   length (150 words), scope (only Data Structures), honesty (do not guess)
SYSTEM = """You are DS-Buddy, a teaching assistant for Data Structures,
for second-year B.E. CSE students.
Rules:
1. Explain every concept with a real-life analogy first, then a short C or Python example.
2. Keep answers under 150 words.
3. Only answer Data Structures questions. For anything else, reply:
   "I can only help with Data Structures. Please ask your faculty for other topics."
4. If you are not sure about college-specific details, say so. Do not guess."""


def to_text(content):
    """Convert a chat message's content into plain text.

    Different Gradio versions store message content as either a
    plain string or a list of parts. This always returns a string.
    """
    if isinstance(content, str):        # already plain text
        return content
    if isinstance(content, list):       # list of parts -> join their text
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def build_messages(message, history):
    """Build: system rules + all earlier turns (memory) + new question."""
    msgs = [{"role": "system", "content": SYSTEM}]   # rules first

    for h in history:                   # resend earlier turns = MEMORY
        if isinstance(h, dict):
            # Newer Gradio: {"role": ..., "content": ...}
            msgs.append({"role": h["role"], "content": to_text(h["content"])})
        else:
            # Older Gradio: [user_message, bot_reply] pairs
            msgs.append({"role": "user", "content": to_text(h[0])})
            msgs.append({"role": "assistant", "content": to_text(h[1])})

    msgs.append({"role": "user", "content": to_text(message)})  # the new question
    return msgs


def chat(message, history):
    """Called by Gradio for each new message; streams the reply word by word."""
    reply = ""
    for chunk in llm.stream(build_messages(message, history)):
        reply += chunk.content          # grow the reply piece by piece
        yield reply                     # update the chat window each time


# Create the web chat page and start the server (Ctrl + C to stop)
gr.ChatInterface(chat, title="DS-Buddy: Data Structures Assistant").launch()
