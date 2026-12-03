# ============================================================
# Program 3 (Demo 4): Chatbot with memory and a web interface
#                     (Groq Cloud)
# ------------------------------------------------------------
# Purpose : Build a real chatbot in a web page and show that
#           "memory" simply means RESENDING all earlier messages
#           to the LLM every time.
#
#           An LLM itself remembers nothing between calls.
#           Each time you ask something, we send:
#             system message + all earlier turns + the new question
#
# Before running:
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#   - pip install gradio langchain-groq python-dotenv
#
# How to run:
#   python program3_chatbot_with_memory.py
#
# Expected output:
#   A link such as  http://127.0.0.1:7860  -> open it in a browser and chat.
#   To stop the program, press  Ctrl + C  in the terminal.
#
# Try this in the browser:
#   1. "What is a linked list?"  then  "Show it in C."
#      -> The second answer builds on the first, because history is resent.
#   2. "What is our college's internal mark split?"
#      -> The bot either refuses or makes something up. Making things up
#         is called HALLUCINATION. RAG (Session 4) solves this problem.
# ============================================================

import gradio as gr                     # library to build a simple web UI in Python
from dotenv import load_dotenv          # reads the .env file
from langchain_groq import ChatGroq

load_dotenv()                           # loads GROQ_API_KEY from the .env file

MODEL = "openai/gpt-oss-120b"           # model name on Groq

# temperature 0.3: slightly higher than 0, so replies sound friendlier, less robotic
llm = ChatGroq(model=MODEL, temperature=0.3)

# The SYSTEM message: the bot's identity and rules for the whole chat.
# It is sent at the start of EVERY request.
SYSTEM = ("You are a friendly teaching assistant for engineering students. "
          "Explain simply, with an example. Keep answers under 150 words.")


def to_text(content):
    """Convert a chat message's content into plain text.

    Different Gradio versions store message content differently:
      - as a plain string:   "Hello"
      - as a list of parts:  [{"type": "text", "text": "Hello"}]
    This function always returns a plain string.
    """
    if isinstance(content, str):        # already plain text -> return as it is
        return content
    if isinstance(content, list):       # list of parts -> join the text of each part
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)                 # anything else -> convert to string


def build_messages(message, history):
    """Create the full list of messages to send to the LLM.

    message : the new question typed by the user (a string)
    history : all earlier turns of this chat (given by Gradio)

    Result looks like:
      [ {"role": "system",    "content": SYSTEM},
        {"role": "user",      "content": "earlier question"},
        {"role": "assistant", "content": "earlier answer"},
        ...
        {"role": "user",      "content": message} ]
    """
    msgs = [{"role": "system", "content": SYSTEM}]   # always start with the rules

    for h in history:                   # resend every earlier turn = MEMORY
        if isinstance(h, dict):
            # Newer Gradio: each item is already {"role": ..., "content": ...}
            msgs.append({"role": h["role"], "content": to_text(h["content"])})
        else:
            # Older Gradio: each item is a pair [user_message, bot_reply]
            msgs.append({"role": "user", "content": to_text(h[0])})
            msgs.append({"role": "assistant", "content": to_text(h[1])})

    msgs.append({"role": "user", "content": to_text(message)})  # finally, the new question
    return msgs


def chat(message, history):
    """Called by Gradio every time the user sends a message.

    It streams the reply: 'yield' sends the partial reply to the
    web page again and again, so the text appears word by word.
    """
    reply = ""
    for chunk in llm.stream(build_messages(message, history)):
        reply += chunk.content          # add the new piece to the reply so far
        yield reply                     # show the reply-so-far in the chat window


# Create the web chat page and start the local web server.
# The program keeps running until you press Ctrl + C in the terminal.
gr.ChatInterface(chat, title="Engineering Teaching Assistant").launch()
