# ============================================================
# Program 8 (Task 3 answer): Attendance eligibility tool
# ------------------------------------------------------------
# Purpose : Encode a FIXED college rule as an exact, reliable tool,
#           and give it to the agent from Program 7.
#
# attendance_check(classes_attended, classes_held) applies the
# handbook's rule (page 1) exactly:
#   Attendance       Result
#   80% or above     Eligible to write the exam
#   70% - 79%        Not eligible yet; may apply for medical
#                    condonation (Rs. 500 per course)
#   Below 70%        Not eligible; must re-register for the course
#
# It also REJECTS impossible inputs (e.g. attended more than held).
#
# Teaching point:
#   Fixed college rules belong in CODE, where they are exact and
#   consistent. Left to the LLM, it might use the common "75% rule"
#   from its training data instead of OUR college's 80% rule.
#
# Before running:
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#   - Uses calculator and wikipedia_search (Program 6) and
#     run_agent (Program 7) - they are imported below.
#
# How to run:
#   python program8_attendance_tool.py
#
# Expected output (tool results tested):
#   Question          Tool the agent should choose    Result
#   52 out of 64      attendance_check(52, 64)        81.25%, eligible
#   46 of 64          attendance_check(46, 64)        71.88%, may apply for condonation
#   15% of 64         calculator("15 / 100 * 64")     9.6
#   70 of 64          attendance_check(70, 64)        Error message; the agent should
#                                                     say the input is impossible
#
# Program 9 IMPORTS attendance_check from this file.
# ============================================================

from langchain_core.tools import tool
from program6_agent_tools import calculator, wikipedia_search
from program7_agent_loop import run_agent


@tool
def attendance_check(classes_attended: int, classes_held: int) -> str:
    """Check if a student is eligible to write the end semester exam based on attendance.
    Uses the college rule: 80% or above is eligible, 70% to 79% may apply for
    medical condonation, below 70% is not eligible.
    Input: classes_attended and classes_held as whole numbers."""
    # Reject impossible inputs with a clear message the LLM can explain
    if classes_held <= 0 or classes_attended < 0 or classes_attended > classes_held:
        return ("Error: classes_attended must be between 0 and classes_held, "
                "and classes_held must be above 0.")

    pct = classes_attended / classes_held * 100

    # The handbook rule (page 1), checked from the highest band down
    if pct >= 80:
        status = "Eligible to write the exam."
    elif pct >= 70:
        status = "Not eligible yet; may apply for medical condonation (Rs. 500 per course)."
    else:
        status = "Not eligible; must re-register for the course."

    return f"Attendance: {pct:.2f}%. {status}"          # :.2f -> 2 decimal places


# ------------------------------------------------------------
# Demo. Runs ONLY when you run this file directly, NOT when
# Program 9 imports attendance_check.
# ------------------------------------------------------------
if __name__ == "__main__":
    # Give the agent all three tools. run_agent() binds them to the model,
    # so we do NOT need to change the agent loop at all.
    tools = [calculator, wikipedia_search, attendance_check]

    for q in ["Can a student with 52 out of 64 classes write the exam?",
              "A student attended 46 of 64 classes. What are their options?",
              "What is 15% of 64?",
              "Is a student with 70 of 64 classes eligible?"]:
        print(f"\nQ: {q}")
        print("A:", run_agent(q, tools))
