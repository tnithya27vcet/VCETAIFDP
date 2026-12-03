# ============================================================
# agent_app.py: Student Helpdesk Agent - web chat version
# ------------------------------------------------------------
# Purpose : The same agent as Programs 1-3 (agentic RAG with
#           LangGraph), but with a chat web page made with Gradio.
#
#   - The tools come from Program 1, the graph from Program 2.
#     Nothing new is built here: only a web page is added.
#   - Each browser tab gets its OWN memory thread, so two students
#     chatting at the same time do not see each other's conversation.
#   - Below each answer, the tools the agent used are listed,
#     so you can see HOW it found the answer.
#
# Model used:
#   - openai/gpt-oss-120b on Groq Cloud (needs GROQ_API_KEY).
#   - Embeddings: all-MiniLM-L6-v2, on your computer.
#
# Before running:
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#   - Vellalar_Academic_Regulations_Sample.pdf in this folder
#     (or the chroma_regulations_v2 folder already built by Program 1).
#
# How to run:
#   python agent_app.py
#   then open http://127.0.0.1:7860 in your browser.
#   Press Ctrl + C in the terminal to stop the app.
# ============================================================

import gradio as gr                                  # library to build a simple web UI in Python
from langgraph.errors import GraphRecursionError     # raised if the step limit is reached
from program2_build_graph import graph               # the agent (tools from Program 1 are inside it)


def respond(message, history, request: gr.Request):
    """Called by Gradio every time the user sends a message.
    message : the new question typed by the user
    history : earlier messages shown on screen (not needed: the graph's
              MEMORY already stores the conversation)
    request : details of the browser tab, used for its own thread_id"""

    # session_hash is a unique id for this browser tab -> one memory thread per tab
    thread = getattr(request, "session_hash", None) or "web"
    config = {"configurable": {"thread_id": thread}, "recursion_limit": 10}

    steps = []                                       # the tool calls, shown under the answer
    try:
        # Same streaming loop as chat() in Program 3, but we COLLECT the
        # steps instead of printing them, and RETURN the final answer.
        for update in graph.stream({"messages": [("user", message)]}, config,
                                   stream_mode="updates"):
            for node, data in update.items():
                for msg in data["messages"]:
                    if node == "agent" and msg.tool_calls:        # the agent asked for tool(s)
                        for call in msg.tool_calls:
                            steps.append(f"🔧 {call['name']}({call['args']})")
                    elif node == "agent":                         # final answer
                        trace = ("\n\n_Tools used: " + "; ".join(steps) + "_") if steps else ""
                        return msg.content + trace
    except GraphRecursionError:
        return "Sorry, I could not finish that within the step limit."
    return "Sorry, no answer was produced."


# Build the chat page. The examples appear as buttons the user can click.
gr.ChatInterface(respond, title="Student Helpdesk Agent (LangGraph + RAG + Groq)",
                 examples=["What is the fine for returning a library book late?",
                           "I attended 52 out of 64 classes. Can I write the exam?",
                           "If I return 2 books 15 days late, how much fine do I pay?"]).launch()
