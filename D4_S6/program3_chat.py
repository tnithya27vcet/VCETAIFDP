# ============================================================
# Program 3 (Step 3): Chat with the agent and watch it think
# ------------------------------------------------------------
# Purpose : Define chat(question, thread_id), which runs the graph in
#           STREAMING mode and prints every step as it happens:
#
#     [agent] calls ...    the LLM decided to use a tool, with these inputs
#     [tools] ... -> ...   the tool's result (first 100 characters)
#     ASSISTANT: ...       the final answer
#
#   recursion_limit = 10 is the safety step limit (like max_steps in
#   Session 5). If it is reached, a friendly message is printed
#   instead of a long error.
#
# Model used:
#   - openai/gpt-oss-120b on Groq Cloud (needs GROQ_API_KEY).
#
# Teaching point:
#   The LAST question is the best showcase. The agent must first
#   LOOK UP the fine rate (search_regulations), then CALCULATE with
#   it (calculator) - two rounds of the reason-act-observe loop.
#   We never wrote an "if" choosing the tool: the LLM decided.
#
# Before running:
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#
# How to run:
#   python program3_chat.py
#
# Expected behaviour:
#   Question                Tools the agent should use         Correct answer
#   ----------------------  ---------------------------------  ---------------------------
#   Hello                   none                               a greeting + what it can do
#   Library fine            search_regulations                 Rs. 2 per day per book (page 5)
#   52 of 64 classes        attendance_check, usually also     81.25%, eligible;
#                           search_regulations                 rule is 80% (page 1)
#   2 books, 15 days late   search_regulations, then           Rs. 60
#                           calculator("2 * 15 * 2")
#   (Agent answers vary a little between runs. If it picks a wrong
#    tool, run it again and discuss why.)
#
# Programs 4 and 5 IMPORT chat() from this file.
# ============================================================

from langgraph.errors import GraphRecursionError     # raised if the step limit is reached
from program2_build_graph import graph               # the agent graph from Program 2


def chat(question, thread_id="demo", agent_graph=graph):
    """Send one question to the agent and print every step it takes.

    thread_id   : selects the conversation MEMORY (same id = same conversation).
    agent_graph : which graph to use. Program 5 passes its own graph
                  that has more tools; normally the default is used."""

    # "configurable" -> thread_id picks the memory; recursion_limit is the safety step limit
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 10}
    print(f"\nUSER: {question}")
    try:
        # stream_mode="updates" gives each node's output AS SOON AS that node finishes,
        # as a dictionary like {"agent": {"messages": [...]}} or {"tools": {...}}
        for update in agent_graph.stream({"messages": [("user", question)]}, config,
                                         stream_mode="updates"):
            for node, data in update.items():
                for msg in data["messages"]:
                    if node == "agent" and msg.tool_calls:        # the agent asked for tool(s)
                        for call in msg.tool_calls:
                            print(f"  [agent] calls {call['name']}({call['args']})")
                    elif node == "tools":                         # a tool's result
                        print(f"  [tools] {msg.name} -> {msg.content[:100]}...")
                    else:                                         # agent replied with text: final answer
                        print("ASSISTANT:", msg.content)
    except GraphRecursionError:
        print("ASSISTANT: Sorry, I could not finish that within the step limit.")


# ------------------------------------------------------------
# Demo. Runs ONLY when you run this file directly, NOT when
# Programs 4 and 5 import chat().
# ------------------------------------------------------------
if __name__ == "__main__":
    chat("Hello! What can you help me with?")                                           # no tool expected
    chat("What is the fine for returning a library book late?")                         # RAG tool
    chat("I attended 52 out of 64 classes. Can I write the exam? What does the rule say?")  # two tools
    chat("If I return 2 books 15 days late, how much fine do I pay?")                   # look up, then calculate
