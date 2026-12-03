# ============================================================
# Program 1 (Step 1): The agent's tools
# ------------------------------------------------------------
# Purpose : Build (or open) the regulations index and create the
#           THREE tools our helpdesk agent is allowed to use.
#
#   Tool                What it does                        Notes
#   ------------------  ----------------------------------  ----------------------------
#   search_regulations  RAG as a tool: returns the 3 most   Each chunk is labelled with
#                       relevant handbook chunks            its section and page number,
#                                                           so the agent can cite them.
#   attendance_check    Applies the 80% / 70% attendance    Exact rule in Python code -
#                       rule from the handbook              no guessing by the LLM.
#   calculator          Safe arithmetic (fees, fines, %)    Same safe parser as
#                                                           Session 5. eval() is NEVER used.
#
# The docstring matters!
#   The @tool decorator turns each function's NAME, DOCSTRING and
#   TYPE HINTS into a description the LLM reads to decide WHEN and
#   HOW to use the tool. A vague docstring = a confused agent.
#
# Models used:
#   - Embeddings : all-MiniLM-L6-v2, runs on your computer
#                  (Groq does not offer an embedding model).
#   - No LLM is needed in this program: we test a tool directly.
#
# Teaching point:
#   In Session 4, retrieval ran on EVERY question. Here, document
#   search is just ONE tool among several - the agent will decide
#   WHEN to use it. This is called "agentic RAG".
#
# Before running:
#   - Vellalar_Academic_Regulations_Sample.pdf must be in this folder.
#   - Internet the FIRST time (downloads the embedding model, ~90 MB).
#
# How to run:
#   python program1_tools.py
#
# Expected output:
#   The first 200 characters of the page 5 library chunk,
#   starting with  [Library and Conduct, page 5]
#   followed by the results of the other two tools.
#
# Programs 2-5 and agent_app.py IMPORT the tools from this file.
# ============================================================

import os                              # os: check whether the index folder exists
import ast                             # ast: parses a maths expression into a tree, WITHOUT running it
import operator                        # operator: + - * / as ordinary functions
from langchain_core.tools import tool  # turns a Python function into an LLM tool
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ------------------------------------------------------------
# Part A: The regulations index (the "R" in RAG)
# ------------------------------------------------------------
PDF = "Vellalar_Academic_Regulations_Sample.pdf"
DB_DIR = "chroma_regulations_v2"       # same index folder name as Session 5
COLLECTION = "regulations_v2"          # name of the table inside the database

# Which handbook section is on which page (we know this by reading the PDF)
SECTIONS = {1: "Attendance", 2: "Internal Assessment", 3: "Examinations",
            4: "Fees", 5: "Library and Conduct"}

# The SAME embedding model must be used to BUILD the index and to SEARCH it.
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

if os.path.exists(DB_DIR):
    # The index was already built (by an earlier run): just open it - fast.
    vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embeddings,
                      collection_name=COLLECTION)
else:
    # No index yet: build it once, with page and section labels on every chunk.
    if not os.path.exists(PDF):
        raise SystemExit(f"'{PDF}' not found. Put the PDF in this folder and run again.")
    docs = PyPDFLoader(PDF).load()                                  # one Document per PDF page
    for d in docs:
        d.metadata["page_no"] = d.metadata["page"] + 1              # PyPDF counts from 0; humans from 1
        d.metadata["section"] = SECTIONS.get(d.metadata["page_no"], "Other")  # "Other" if a page is not listed
    # Split pages into chunks of ~500 characters; each chunk copies its page's labels
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)
    # Embed every chunk and save the vectors in the DB_DIR folder
    vectordb = Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR,
                                     collection_name=COLLECTION)


# ------------------------------------------------------------
# Part B: The tools
# ------------------------------------------------------------

# Tool 1: RAG search.
# Returns the chunks labelled with section and page, so the agent can cite them.
@tool
def search_regulations(query: str) -> str:
    """Search the college's academic regulations handbook.
    Use this for ANY question about college rules: attendance, internal marks,
    exams, revaluation, fees, scholarships, library or conduct.
    Input: a short search phrase, for example 'revaluation fee'."""
    docs = vectordb.similarity_search(query, k=3)        # the 3 chunks closest in meaning to the query
    # Put a label like "[Fees, page 4]" in front of each chunk, and join them with blank lines
    return "\n\n".join(f"[{d.metadata['section']}, page {d.metadata['page_no']}] {d.page_content}"
                       for d in docs)


# Tool 2: the handbook's attendance rule, applied EXACTLY in code.
# (An LLM can make arithmetic or comparison mistakes; Python cannot.)
@tool
def attendance_check(classes_attended: int, classes_held: int) -> str:
    """Check if a student is eligible to write the end semester exam based on attendance.
    Use this whenever the user gives classes attended and classes held.
    Input: classes_attended and classes_held as whole numbers."""
    # Reject impossible inputs, e.g. 70 attended out of 64 held
    if classes_held <= 0 or classes_attended < 0 or classes_attended > classes_held:
        return "Error: classes_attended must be between 0 and classes_held."
    pct = classes_attended / classes_held * 100
    if pct >= 80:                                         # handbook: 80% or more -> eligible
        status = "Eligible to write the exam."
    elif pct >= 70:                                       # 70-79% -> medical condonation possible
        status = "Not eligible yet; may apply for medical condonation (Rs. 500 per course)."
    else:                                                 # below 70% -> must repeat the course
        status = "Not eligible; must re-register for the course."
    # We also state the rule itself in the result. Without it, the LLM (tested)
    # sometimes "remembered" a 75% rule from other colleges and quoted that instead.
    return f"Attendance: {pct:.2f}%. {status} (College rule: minimum 80% attendance needed.)"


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
    """Work out a parsed maths expression, allowing ONLY numbers and the OPS above.
    Anything else (names, function calls, imports...) raises an error."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value                                                     # a plain number
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:                  # e.g. 2 * 15
        return OPS[type(node.op)](safe_eval(node.left), safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:                # e.g. -5
        return OPS[type(node.op)](safe_eval(node.operand))
    raise ValueError("Unsupported expression")


# Tool 3: calculator for any other arithmetic (fines, fees, percentages)
@tool
def calculator(expression: str) -> str:
    """Evaluate a maths expression. Use for any other arithmetic, such as fees or fines.
    Input example: '15 * 2 * 4'"""
    try:
        tree = ast.parse(expression, mode="eval")         # text -> tree (nothing is run yet)
        return str(round(safe_eval(tree.body), 4))        # walk the tree safely
    except Exception:
        return "Error: invalid expression. Use numbers and + - * / ** % only."


# The list of tools given to the agent in Program 2
tools = [search_regulations, attendance_check, calculator]


# ------------------------------------------------------------
# Test each tool on its own, BEFORE any agent is involved.
# Runs ONLY when you run this file directly, NOT when another
# program imports the tools from it.
# ------------------------------------------------------------
if __name__ == "__main__":
    # A tool is called with .invoke() and a dictionary of its inputs
    print("search_regulations ->")
    print(search_regulations.invoke({"query": "library fine"})[:200])

    print("\nattendance_check(52, 64) ->",
          attendance_check.invoke({"classes_attended": 52, "classes_held": 64}))

    print("calculator('2 * 15 * 2') ->", calculator.invoke({"expression": "2 * 15 * 2"}))
    print("calculator(\"__import__('os')\") ->",                 # unsafe input is rejected
          calculator.invoke({"expression": "__import__('os')"}))
