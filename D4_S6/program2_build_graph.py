# ============================================================
# Program 2 (Step 2): Build the agent as a LangGraph graph
# ------------------------------------------------------------
# Purpose : Wire LangGraph's building blocks into a working agent.
#           In Session 5 we wrote the agent loop BY HAND (Program 7).
#           Here LangGraph runs the same reason -> act -> observe loop.
#
#   Building block     In the code
#   -----------------  --------------------------------------------------
#   STATE              MessagesState: the list of chat messages,
#                      shared by all nodes
#   NODE 1 - agent     agent(): sends system prompt + messages to the
#                      LLM (REASON)
#   NODE 2 - tools     ToolNode(tools): runs whatever tools the LLM
#                      asked for (ACT)
#   EDGES              START -> agent, and tools -> agent
#                      (OBSERVE the result, then reason again)
#   CONDITIONAL EDGE   tools_condition: after "agent", go to "tools" if
#                      a tool was requested, otherwise END
#   MEMORY             InMemorySaver(): saves each conversation's
#                      messages under a thread_id
#
#   Picture of the graph:
#
#        START --> agent --(tool requested?)--yes--> tools
#                    ^            |                    |
#                    |            no                   |
#                    |            v                    |
#                    |           END                   |
#                    +---------------------------------+
#
# Model used:
#   - openai/gpt-oss-120b on Groq Cloud (needs GROQ_API_KEY).
#     It supports tool calling, so it chooses tools reliably.
#
# Before running:
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#   - Program 1 works (this program imports its tools).
#
# How to run:
#   python program2_build_graph.py
#
# Expected output:
#   Mermaid diagram text containing  __start__ --> agent,
#   agent -.-> tools,  agent -.-> __end__  and  tools --> agent.
#   Paste it into https://mermaid.live to see the picture.
#   (Dotted arrows -.-> are the conditional edges.)
#
# Programs 3, 4, 5 and agent_app.py IMPORT build_graph() from this file.
# ============================================================

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, START, MessagesState    # graph builder, start point, message state
from langgraph.prebuilt import ToolNode, tools_condition        # ready-made tool runner and router
from langgraph.checkpoint.memory import InMemorySaver           # memory that lasts while the program runs
from program1_tools import tools                                # the three tools from Program 1

load_dotenv()                                    # loads GROQ_API_KEY from the .env file

MODEL = "openai/gpt-oss-120b"
llm = ChatGroq(model=MODEL, temperature=0)       # temperature 0: same question -> (nearly) same answer

# The system prompt: our standing instructions, telling the agent
# which tool to use for which kind of question.
#
# Why the "never use outside knowledge" and "always use attendance_check" lines?
# Without them, gpt-oss-120b (tested) sometimes:
#   - said the attendance rule was 75% - common in other colleges, but OUR
#     handbook says 80%. A big model "knows" a lot, and mixes it in.
#   - worked out 52/64 itself instead of calling attendance_check.
# Lesson: a large model needs clear limits, otherwise it answers from its own
# general knowledge instead of from OUR documents and OUR tools.
SYSTEM = """You are the student helpdesk assistant of Vellalar Engineering College.
- For any question about college rules, use search_regulations and answer only from its
  results, mentioning the page number. If the results do not cover it, say so.
- Never use your own general knowledge of college rules; other colleges' rules may differ.
- When the user gives classes attended and classes held, always use attendance_check;
  do not calculate attendance yourself.
- Use calculator for any other arithmetic.
- For greetings or general chat, answer directly without tools.
Keep answers short and clear, in plain text (no LaTeX)."""


def build_graph(tool_list):
    """Build the agent graph for the given list of tools.

    Why a function?  Program 5 adds NEW tools. Both the LLM (bind_tools)
    and the ToolNode must receive the SAME new list - forgetting one of
    them is the most common mistake. Calling build_graph(new_tools)
    updates both in one go."""

    # bind_tools tells the LLM which tools exist (their names, docstrings, inputs),
    # so it can reply with a TOOL REQUEST instead of ordinary text.
    llm_with_tools = llm.bind_tools(tool_list)

    def agent(state: MessagesState):                         # NODE 1: REASON
        # state["messages"] holds the WHOLE conversation so far.
        # The system prompt is placed in front on every call (it is not stored in memory).
        reply = llm_with_tools.invoke([SystemMessage(SYSTEM)] + state["messages"])
        return {"messages": [reply]}                          # LangGraph APPENDS this to the message list

    builder = StateGraph(MessagesState)                       # STATE: the message list
    builder.add_node("agent", agent)                          # NODE 1: reason
    builder.add_node("tools", ToolNode(tool_list))            # NODE 2: act (runs the requested tools)
    builder.add_edge(START, "agent")                          # EDGE: always start with the agent
    builder.add_conditional_edges("agent", tools_condition)   # CONDITIONAL EDGE: tools or END?
    builder.add_edge("tools", "agent")                        # EDGE: observe the result, reason again
    return builder.compile(checkpointer=InMemorySaver())      # MEMORY: remembers each thread_id


# Build the agent once with Program 1's three tools.
# Other programs simply do:  from program2_build_graph import graph
graph = build_graph(tools)


# ------------------------------------------------------------
# Runs ONLY when you run this file directly.
# ------------------------------------------------------------
if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())      # paste this text into mermaid.live
