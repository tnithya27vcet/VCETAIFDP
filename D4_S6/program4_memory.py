# ============================================================
# Program 4 (Step 4): Memory with thread_id
# ------------------------------------------------------------
# Purpose : Show that the SAME thread remembers earlier messages,
#           and a NEW thread starts with an empty memory.
#
#   We send three messages using two different thread_id values:
#
#   thread_id    Message                          What happens
#   -----------  -------------------------------  ------------------------------
#   student-1    "I attended 46 out of 64..."     71.88% -> not eligible yet
#   student-1    "What are my options then?"      REMEMBERS 46 of 64 and explains
#                                                 medical condonation (70-79%,
#                                                 medical certificate,
#                                                 Rs. 500 per course)
#   student-2    "What are my options then?"      NEW conversation: the agent does
#                                                 not know what "then" means, so
#                                                 it should ask for details
#
# How does memory work?
#   The InMemorySaver (Program 2) saves the message list of every
#   thread_id. When the same thread_id is used again, LangGraph loads
#   the old messages first and adds the new question to them.
#
# Teaching point:
#   Same graph, different thread_id - that is memory.
#   InMemorySaver forgets everything when the program stops; LangGraph
#   also offers SQLite and PostgreSQL checkpointers for permanent memory.
#
# Model used:
#   - openai/gpt-oss-120b on Groq Cloud (needs GROQ_API_KEY).
#
# Before running:
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#
# How to run:
#   python program4_memory.py
# ============================================================

from program3_chat import chat         # chat() and the agent graph from Programs 2 and 3

chat("I attended 46 out of 64 classes. Am I eligible?", thread_id="student-1")
chat("What are my options then?", thread_id="student-1")      # remembers 46/64
chat("What are my options then?", thread_id="student-2")      # new thread: no memory
