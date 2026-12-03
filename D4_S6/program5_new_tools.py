# ============================================================
# Program 5 (Mini project, Option 1 answer):
#            Student Query Helper v2 - two new tools
# ------------------------------------------------------------
# Purpose : Extend the agent by adding TOOLS ONLY - the graph design
#           from Program 2 stays exactly the same.
#
#   New tool         What it does                          Handbook
#   ---------------  ------------------------------------  --------
#   late_fee         Rs. 100 per day late, capped at       page 4
#                    a maximum of Rs. 1,500
#   internal_marks   Internal marks out of 40:             page 2
#                    CAT1 (15) + CAT2 (15) + assignment (5)
#                    + attendance marks (5) from the table:
#                      96%+ -> 5, 91-95% -> 4, 86-90% -> 3,
#                      80-85% -> 2, below 80% -> 0
#
#   Then: put all FIVE tools in one list, build a new graph with it,
#   and ask the four project questions in ONE conversation thread.
#
# Common mistake:
#   Adding a tool to the list but forgetting to rebuild the graph.
#   Both bind_tools(tools) (the LLM must KNOW the tool) and
#   ToolNode(tools) (the graph must be able to RUN it) need the new
#   list. build_graph(new_list) from Program 2 does both.
#
# Model used:
#   - openai/gpt-oss-120b on Groq Cloud (needs GROQ_API_KEY).
#
# Before running:
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#
# How to run:
#   python program5_new_tools.py
#
# Expected output:
#   Question                              Tool                            Correct answer
#   ------------------------------------  ------------------------------  -----------------------
#   7 days late                           late_fee(7)                     Rs. 700
#   20 days late                          late_fee(20)                    Rs. 1,500 (capped)
#   CAT1 12, CAT2 13, assignment 4, 92%   internal_marks(12, 13, 4, 92)   33/40 (92% earns 4
#                                                                         attendance marks)
#   Revaluation fee                       search_regulations              Rs. 400 per course,
#                                                                         within 7 days (page 3)
# ============================================================

from langchain_core.tools import tool
from program1_tools import search_regulations, attendance_check, calculator   # the 3 old tools
from program2_build_graph import build_graph                                  # builds a graph for any tool list
from program3_chat import chat                                                # prints each agent step


# New tool 1: the handbook's late fee rule (page 4)
@tool
def late_fee(days_late: int) -> str:
    """Calculate the tuition late fee: Rs. 100 per day after the due date,
    up to a maximum of Rs. 1,500. Input: number of days late as a whole number."""
    if days_late < 0:
        return "Error: days_late cannot be negative."
    fee = min(days_late * 100, 1500)                 # min() keeps it at Rs. 1,500 or less
    # Tell the user when the cap was applied, so the answer is not confusing
    note = " (capped at the maximum of Rs. 1,500)" if days_late * 100 > 1500 else ""
    return f"Late fee for {days_late} day(s): Rs. {fee}{note}."


# New tool 2: internal marks out of 40 (handbook page 2)
@tool
def internal_marks(cat1: float, cat2: float, assignment: float, attendance_percent: float) -> str:
    """Calculate a theory course's internal marks out of 40.
    CAT 1 and CAT 2 are out of 15 each, assignment is out of 5, and attendance
    marks (out of 5) come from the attendance percentage:
    96+ -> 5, 91-95 -> 4, 86-90 -> 3, 80-85 -> 2, below 80 -> 0."""
    # Reject marks outside their allowed ranges (e.g. CAT1 = 18 out of 15)
    if not (0 <= cat1 <= 15 and 0 <= cat2 <= 15 and 0 <= assignment <= 5
            and 0 <= attendance_percent <= 100):
        return "Error: CAT marks must be 0-15, assignment 0-5, attendance 0-100."

    # Attendance marks from the handbook table (checked from the TOP down)
    if attendance_percent >= 96:
        att = 5
    elif attendance_percent >= 91:
        att = 4
    elif attendance_percent >= 86:
        att = 3
    elif attendance_percent >= 80:
        att = 2
    else:
        att = 0

    total = cat1 + cat2 + assignment + att
    # :g prints 12.0 as 12, but keeps 12.5 as 12.5
    return (f"Internal marks: {total:g}/40 (CAT1 {cat1:g} + CAT2 {cat2:g} + "
            f"assignment {assignment:g} + attendance {att}).")


# ------------------------------------------------------------
# Demo. Runs ONLY when you run this file directly.
# ------------------------------------------------------------
if __name__ == "__main__":
    # Give the agent all FIVE tools: build_graph() binds them to the LLM
    # AND gives them to the ToolNode, in one step.
    tools_v2 = [search_regulations, attendance_check, calculator, late_fee, internal_marks]
    graph_v2 = build_graph(tools_v2)

    # The four project test questions, all in one conversation thread ("opt1").
    # agent_graph=graph_v2 tells chat() to use the NEW graph, not Program 2's.
    chat("I paid my fees 7 days late. What is the late fee?", "opt1", graph_v2)
    chat("I paid 20 days late. How much?", "opt1", graph_v2)       # "20 days late" of WHAT? memory knows: fees
    chat("CAT1 12, CAT2 13, assignment 4, attendance 92%. What are my internal marks?", "opt1", graph_v2)
    chat("What is the revaluation fee?", "opt1", graph_v2)
