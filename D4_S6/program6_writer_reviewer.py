# ============================================================
# Program 6 (Mini project, Option 2 answer):
#            Question paper writer and reviewer (multi-agent)
# ------------------------------------------------------------
# Purpose : Build a simple MULTI-AGENT system using the "reviewer
#           pattern": one agent writes, another agent checks, and
#           the paper goes back for revision if needed.
#
#   Part            Role
#   --------------  -------------------------------------------------
#   PaperState      A CUSTOM state with four fields:
#                   topic, paper, feedback, revisions
#                   (Programs 2-5 used the ready-made MessagesState;
#                    here we design our own.)
#   writer node     Writes 5 short-answer questions. On a second round,
#                   it revises the paper using the reviewer's feedback.
#                   Temperature 0.5 for some creativity.
#   reviewer node   Checks the paper and replies "APPROVED" or lists
#                   the problems. Temperature 0 for strictness.
#   after_review    Conditional edge: END if approved OR after 2 writer
#                   rounds; otherwise send the paper back to the writer.
#
#   Picture of the graph:
#
#     START --> writer --> reviewer --(approved or 2 rounds?)--yes--> END
#                  ^                          |
#                  +------------no------------+
#
# Model used:
#   - openai/gpt-oss-120b on Groq Cloud for BOTH agents (needs GROQ_API_KEY).
#     Same model, two different jobs: the "agent" comes from the
#     PROMPT and the ROLE, not from a different model.
#
# Teaching points:
#   - revisions >= 2 is a safety limit, like max_steps / recursion_limit.
#   - The reviewer is also an LLM, so it can miss problems.
#     A faculty member must still check any paper before real use.
#
# This program is INDEPENDENT of Programs 1-5 (no tools, no PDF).
#
# Before running:
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#
# How to run:
#   python program6_writer_reviewer.py
#
# Expected output:
#   The final 5 questions on Stacks and Queues, the reviewer's last
#   feedback, and "Writer rounds: 1" (approved first time) or
#   "Writer rounds: 2" (revised once).
# ============================================================

from typing import TypedDict           # to describe the fields of our custom state
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

load_dotenv()                          # loads GROQ_API_KEY from the .env file

MODEL = "openai/gpt-oss-120b"
writer_llm = ChatGroq(model=MODEL, temperature=0.5)    # some creativity for writing
reviewer_llm = ChatGroq(model=MODEL, temperature=0)    # strict and consistent for checking


# The shared state: every node READS these fields and returns the ones it UPDATES.
class PaperState(TypedDict):
    topic: str         # what the paper is about
    paper: str         # the latest version of the question paper
    feedback: str      # the reviewer's latest comments ("APPROVED" or a list of problems)
    revisions: int     # how many times the writer has written the paper


# Agent 1: writes (or revises) the question paper
def writer(state: PaperState):
    prompt = (f"Write 5 short-answer exam questions (2 marks each) on '{state['topic']}' "
              "for second-year B.E. students. Number them. Questions only.")
    if state.get("feedback"):                       # second round: include the reviewer's comments
        prompt += (f"\n\nRevise this earlier paper:\n{state['paper']}\n\n"
                   f"Reviewer feedback to fix:\n{state['feedback']}")
    paper = writer_llm.invoke(prompt).content
    print(f"--- writer finished round {state.get('revisions', 0) + 1}")
    # Return ONLY the fields that changed; LangGraph merges them into the state
    return {"paper": paper, "revisions": state.get("revisions", 0) + 1}   # count writer rounds


# Agent 2: reviews the paper and approves it or lists the problems
def reviewer(state: PaperState):
    prompt = (f"You are a strict exam reviewer. Topic: '{state['topic']}'.\n"
              f"Paper:\n{state['paper']}\n\n"
              "Check that every question is on the topic, clear, and answerable in a few lines. "
              "If all are fine, reply with exactly: APPROVED. "
              "Otherwise list each problem in one line.")
    feedback = reviewer_llm.invoke(prompt).content
    print("--- reviewer says:", feedback.splitlines()[0] if feedback else "(empty)")
    return {"feedback": feedback}


# Conditional edge: decide where to go AFTER the reviewer
def after_review(state: PaperState):
    if state["feedback"].strip().upper().startswith("APPROVED") or state["revisions"] >= 2:
        return END                        # approved, or safety limit reached
    return "writer"                       # one more round with the feedback


# Build the graph
builder = StateGraph(PaperState)
builder.add_node("writer", writer)
builder.add_node("reviewer", reviewer)
builder.add_edge(START, "writer")                                         # always start by writing
builder.add_edge("writer", "reviewer")                                    # every paper gets reviewed
builder.add_conditional_edges("reviewer", after_review, ["writer", END])  # list the possible next nodes
paper_graph = builder.compile()        # no memory needed: one run per paper


# Run once, starting with an empty paper and no feedback.
# invoke() runs the graph to the END and returns the final state.
result = paper_graph.invoke({"topic": "Stacks and Queues", "paper": "",
                             "feedback": "", "revisions": 0})

print("\n========== FINAL PAPER ==========")
print(result["paper"])
print("\nReviewer:", result["feedback"])
print("Writer rounds:", result["revisions"])
