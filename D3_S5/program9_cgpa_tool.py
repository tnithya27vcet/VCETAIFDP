# ============================================================
# Program 9 (Task 4 bonus answer): CGPA calculator tool
# ------------------------------------------------------------
# Purpose : An example of a subject-useful custom tool, with simple
#           string inputs and careful input checks.
#
# cgpa_calculator(grade_points, credits) computes the
# CREDIT-WEIGHTED average of grade points:
#
#              sum of (grade point x credits)
#     CGPA  =  ------------------------------
#                    sum of credits
#
# Why are the inputs comma-separated STRINGS such as '9, 8, 10, 7'
# and not Python lists? Models fill in simple strings more reliably
# than lists, so the tool is easier for the LLM to call correctly.
#
# Input checks (each returns a clear error the LLM can explain):
#   - the number of grade points and credits must match
#   - grade points must be 0 to 10, credits must be positive
#   - every value must be a number
#
# Before running:
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#   - Imports the tools from Programs 6 and 8, and run_agent from Program 7.
#
# How to run:
#   python program9_cgpa_tool.py
#
# Expected output (tool tested):
#   Grade points 9, 8, 10, 7 with credits 4, 3, 3, 2 give
#   CGPA = 8.67 (total credits 12).
#   Calculation: (9x4 + 8x3 + 10x3 + 7x2) / 12 = 104 / 12 = 8.67
# ============================================================

from langchain_core.tools import tool
from program6_agent_tools import calculator, wikipedia_search
from program7_agent_loop import run_agent
from program8_attendance_tool import attendance_check


@tool
def cgpa_calculator(grade_points: str, credits: str) -> str:
    """Calculate GPA/CGPA as the credit-weighted average of grade points.
    Use this whenever the user gives grade points and credits.
    Inputs: comma-separated numbers in the same order, for example
    grade_points='9, 8, 10, 7' and credits='4, 3, 3, 2'."""
    try:
        # Turn the text into lists of numbers: "9, 8" -> [9.0, 8.0]
        gp = [float(x) for x in grade_points.split(",")]
        cr = [float(x) for x in credits.split(",")]

        # Every grade needs a credit, and there must be at least one course
        if len(gp) != len(cr) or not gp:
            return "Error: give the same number of grade points and credits."
        # Values must be in a sensible range
        if any(g < 0 or g > 10 for g in gp) or any(c <= 0 for c in cr):
            return "Error: grade points must be 0 to 10 and credits must be positive."

        # Weighted average: zip pairs each grade with its credit -> (9, 4), (8, 3), ...
        value = sum(g * c for g, c in zip(gp, cr)) / sum(cr)
        return f"CGPA = {value:.2f} (total credits {sum(cr):g})"   # :g drops the ".0" in 12.0
    except ValueError:                       # float() failed: text that is not a number
        return "Error: use comma-separated numbers only."


if __name__ == "__main__":
    # First, test the tool directly (no LLM) to check the maths
    print("Direct test:", cgpa_calculator.invoke({"grade_points": "9, 8, 10, 7",
                                                  "credits": "4, 3, 3, 2"}))

    # Then give the agent all FOUR tools and ask a CGPA question
    tools = [calculator, wikipedia_search, attendance_check, cgpa_calculator]
    q = "My grade points are 9, 8, 10 and 7 for courses of 4, 3, 3 and 2 credits. What is my CGPA?"
    print(f"\nQ: {q}")
    print("A:", run_agent(q, tools))
