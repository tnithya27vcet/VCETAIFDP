# ============================================================
# Program 6 (Step B1): Define the agent's tools
# ------------------------------------------------------------
# Purpose : Create two Python functions the LLM is ALLOWED to call,
#           each with a description the LLM can read.
#
#   Tool             What it does                  Notes
#   ---------------  ----------------------------  -------------------------
#   calculator       Evaluates a maths expression  Uses a SAFE parser
#                                                  (safe_eval): only numbers
#                                                  and + - * / ** % allowed.
#                                                  Python's eval() is NEVER
#                                                  used: it could run ANY code.
#   wikipedia_search Returns a 3-sentence          Needs internet; handles
#                    Wikipedia summary             ambiguous/missing topics.
#
# The docstring matters!
#   The @tool decorator turns each function's NAME, DOCSTRING and
#   TYPE HINTS into the description the LLM reads to decide WHEN
#   and HOW to use the tool. A vague docstring = a confused agent.
#
# Before running:
#   - Internet connection (for the Wikipedia test).
#   - No LLM and no Groq key needed here: we test the tools directly.
#
# How to run:
#   python program6_agent_tools.py
#
# Expected output:
#   calculator -> {'expression': {'title': 'Expression', 'type': 'string'}}
#   81.25
#   Error: invalid expression. Use numbers and + - * / ** % only.
#        (the unsafe input "__import__('os')" was rejected)
#   ...followed by a short Wikipedia summary about Thiruvalluvar.
#
# Programs 7, 8 and 9 IMPORT calculator and wikipedia_search from this file.
# ============================================================

import ast                             # ast parses a maths expression into a tree, WITHOUT running it
import operator                        # operator has + - * / as ordinary functions
import wikipedia                       # simple Wikipedia API wrapper (needs internet)
from langchain_core.tools import tool  # turns a Python function into an LLM tool

# The ONLY maths operations the calculator allows.
# Each Python syntax node type is mapped to the function that does that operation.
OPS = {ast.Add: operator.add,        # a + b
       ast.Sub: operator.sub,        # a - b
       ast.Mult: operator.mul,       # a * b
       ast.Div: operator.truediv,    # a / b
       ast.Pow: operator.pow,        # a ** b
       ast.Mod: operator.mod,        # a % b
       ast.USub: operator.neg,       # -a
       ast.UAdd: operator.pos}       # +a


def safe_eval(node):
    """Work out the value of a parsed expression, allowing only numbers and OPS.
    It calls itself on the left and right parts (recursion), so
    '52 / 64 * 100' is solved as (52 / 64) * 100."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value                                                  # a plain number, e.g. 52
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](safe_eval(node.left), safe_eval(node.right))   # e.g. 52 / 64
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](safe_eval(node.operand))                # e.g. -5
    raise ValueError("Unsupported expression")    # names, function calls, imports... all rejected


# Tool 1: calculator. The docstring below is what the LLM reads.
@tool
def calculator(expression: str) -> str:
    """Evaluate a maths expression and return the result.
    Use this for ANY arithmetic, percentage or calculation.
    Input example: '52 / 64 * 100'"""
    try:
        tree = ast.parse(expression, mode="eval")        # text -> syntax tree (nothing runs yet)
        result = safe_eval(tree.body)                    # walk the tree safely
        return str(round(result, 4))                     # tools return text to the LLM
    except Exception:
        # Return a readable error instead of crashing, so the LLM can try again
        return "Error: invalid expression. Use numbers and + - * / ** % only."


# Tool 2: Wikipedia lookup for general knowledge
@tool
def wikipedia_search(query: str) -> str:
    """Look up general knowledge facts on Wikipedia: people, places, history, science.
    Input: a short topic name, for example 'Thiruvalluvar'.
    Do NOT use this for college rules."""
    try:
        return wikipedia.summary(query, sentences=3, auto_suggest=False)   # first 3 sentences
    except wikipedia.exceptions.DisambiguationError as e:
        return f"Ambiguous topic. Try one of: {', '.join(e.options[:5])}"  # topic has several meanings
    except Exception:
        return "No Wikipedia page found for that topic."


# ------------------------------------------------------------
# Demo. Runs ONLY when you run this file directly, NOT when
# Programs 7-9 import the tools.
# ------------------------------------------------------------
if __name__ == "__main__":
    # What the LLM will "see" for the calculator: its name and input schema
    print(calculator.name, "->", calculator.args)

    # Call the tools directly, exactly as the agent will later.
    # .invoke() takes a dictionary of the tool's inputs.
    print(calculator.invoke({"expression": "52 / 64 * 100"}))
    print(calculator.invoke({"expression": "__import__('os')"}))    # unsafe input -> rejected
    print(wikipedia_search.invoke({"query": "Thiruvalluvar"}))
