# ============================================================
# Program 7 (Step B2): The agent loop, written by hand
# ------------------------------------------------------------
# Purpose : Show EXACTLY how an agent works - reason, act, observe -
#           before LangGraph automates it in Session 6.
#
# How it works:
#   bind_tools(tools) tells the model which tools exist, so it can
#   reply with a TOOL REQUEST instead of ordinary text.
#
#   run_agent(question, tools) repeats this loop, up to max_steps times:
#     1. REASON  : send all messages so far to the LLM.
#     2. If the reply has NO tool calls, it is the final answer -> return it.
#     3. ACT     : run each tool the LLM asked for.
#     4. OBSERVE : add each tool result to the conversation as a
#                  ToolMessage, then loop again so the LLM can read it.
#
# Message types in the conversation:
#   SystemMessage : our instructions to the model (its "job description")
#   HumanMessage  : the user's question
#   AIMessage     : the model's reply (text, or a tool request)
#   ToolMessage   : the result of running a tool
#
# Model used:
#   - openai/gpt-oss-120b on Groq Cloud (needs GROQ_API_KEY).
#     It supports tool calling, so it can choose tools reliably.
#
# Teaching point:
#   We NEVER wrote an "if" statement choosing the tool.
#   The LLM decided which tool to use - and when to use none.
#
# Before running:
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#
# How to run:
#   python program7_agent_loop.py
#
# Expected behaviour (each tool call and result is printed as it happens):
#   Question                          Tool the agent should choose       Correct result
#   Attendance %, 52 of 64            calculator("52 / 64 * 100")        81.25%
#   18% GST on Rs. 45,750             calculator("18 * 45750 / 100")     Rs. 8,235
#   Who wrote the Thirukkural?        wikipedia_search                   Thiruvalluvar
#   Hello!                            no tool                            a short friendly reply
#   (Agent answers vary a little between runs. If it picks the wrong
#    tool, run it again and discuss why.)
#
# Programs 8 and 9 IMPORT run_agent() from this file.
# ============================================================

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from program6_agent_tools import calculator, wikipedia_search

load_dotenv()                                    # loads GROQ_API_KEY from the .env file

MODEL = "openai/gpt-oss-120b"
llm = ChatGroq(model=MODEL, temperature=0)

# The system prompt: our standing instructions to the model.
# Why the "copy every number exactly" line? Without it, the model sometimes
# mis-copied "Rs. 45,750" as 47750 (tested). The calculator then computed the
# WRONG input perfectly. Lesson: a tool is only as correct as the input the
# LLM gives it - so always check the printed tool calls, not just the answer.
SYSTEM = ("You are a helpful assistant. Use the calculator for every calculation "
          "and wikipedia_search for general facts. When you write a calculator expression, "
          "copy every number from the question exactly, without commas. Answer briefly.")


def run_agent(question, tools, max_steps=5):
    """Answer the question, letting the LLM call any of the given tools."""
    tools_by_name = {t.name: t for t in tools}   # look up a tool function by its name
    agent_llm = llm.bind_tools(tools)            # the model now knows these tools exist

    messages = [SystemMessage(SYSTEM), HumanMessage(question)]   # the conversation so far

    for step in range(1, max_steps + 1):         # max_steps stops endless loops
        ai = agent_llm.invoke(messages)          # 1. REASON
        messages.append(ai)                      # remember what the model said

        if not ai.tool_calls:                    # 2. no tool needed -> final answer
            return ai.content

        for call in ai.tool_calls:               # 3. ACT: the model may ask for several tools
            # Each call is a dictionary: {"name": ..., "args": {...}, "id": ...}
            print(f"  step {step}: {call['name']}({call['args']})")
            fn = tools_by_name.get(call["name"])
            result = fn.invoke(call["args"]) if fn else f"Unknown tool: {call['name']}"
            print(f"     -> {str(result)[:120]}")
            # 4. OBSERVE: tool_call_id links this result to the request that asked for it
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "Stopped: step limit reached."


# ------------------------------------------------------------
# Demo. Runs ONLY when you run this file directly, NOT when
# Programs 8 and 9 import run_agent().
# ------------------------------------------------------------
if __name__ == "__main__":
    tools = [calculator, wikipedia_search]       # the two tools from Program 6

    for q in ["A student attended 52 of 64 classes. What is the attendance percentage?",
              "What is 18% GST on Rs. 45,750?",
              "Who wrote the Thirukkural? Answer in one sentence.",
              "Hello! What can you help me with?"]:
        print(f"\nQ: {q}")
        print("A:", run_agent(q, tools))
