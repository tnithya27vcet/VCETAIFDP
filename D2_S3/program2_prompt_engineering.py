# ============================================================
# Program 2 (Demo 3): Prompt engineering in action (Groq Cloud)
# ------------------------------------------------------------
# Purpose : Show how the WORDING of a prompt changes the
#           quality and format of the answer.
#
# Four techniques are shown:
#   1. Weak prompt vs. structured prompt
#      (Role, Task, Context, Format, Constraints)
#   2. Few-shot prompting   - teach a format using examples
#   3. Chain-of-thought     - ask the model to "think step by step"
#   4. Structured output    - get the answer as JSON
#
# All parts use temperature 0, so differences in the answers
# come from the prompt, not from randomness.
#
# Before running:
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#   - pip install langchain-groq python-dotenv
#
# How to run:
#   python program2_prompt_engineering.py
#
# Expected output:
#   1. Weak prompt  : a long, unfocused list of questions.
#      Structured   : exactly 3 short two-mark questions.
#   2. One category : "Infrastructure"
#   3. Step-by-step working; correct answer is 56  (60 - 9 + 5)
#   4. A Python dictionary: name Priya, department ECE, year third
# ============================================================

import json                             # to convert JSON text into a Python dictionary (Part 4)
from dotenv import load_dotenv          # reads the .env file
from langchain_groq import ChatGroq

load_dotenv()                           # loads GROQ_API_KEY from the .env file

MODEL = "openai/gpt-oss-120b"           # model name on Groq

# temperature 0: the most predictable answers, so differences come from the prompt
llm = ChatGroq(model=MODEL, temperature=0)


# ------------------------------------------------------------
# 1. Weak prompt vs. structured prompt
# ------------------------------------------------------------
print("========== 1a. Weak prompt ==========")

# A vague prompt: no audience, no count, no format.
# [:400] prints only the first 400 characters, because the answer is usually very long.
print(llm.invoke("Write questions on DBMS.").content[:400])

print("\n========== 1b. Structured prompt ==========")

# A structured prompt clearly states 5 things:
#   Role        -> who the model should act as
#   Task        -> exactly what to produce
#   Context     -> who the output is for
#   Format      -> how the output should look
#   Constraints -> limits the output must follow
# Triple quotes """ ... """ let us write a string over many lines.
print(llm.invoke("""Role: You are a DBMS professor.
Task: Write 3 two-mark questions on normalisation (1NF to 3NF).
Context: For second-year B.E. CSE students.
Format: A numbered list, questions only.
Constraints: Each question under 20 words.""").content)


# ------------------------------------------------------------
# 2. Few-shot prompting: teach a format by example
#    We give 3 solved examples ("shots"), then a new item with
#    the answer left blank. The model copies the pattern and
#    replies with just one category word.
# ------------------------------------------------------------
print("\n========== 2. Few-shot prompting ==========")

few_shot = """Classify each student feedback as Academic, Infrastructure or Administrative.

Feedback: The projector in room 204 is not working.
Category: Infrastructure

Feedback: Please explain recursion with more examples.
Category: Academic

Feedback: The fee receipt was not issued on time.
Category: Administrative

Feedback: The Wi-Fi in the hostel is very slow.
Category:"""
print(llm.invoke(few_shot).content)     # expected: Infrastructure


# ------------------------------------------------------------
# 3. Chain-of-thought: "Think step by step"
#    Asking the model to show its working usually improves
#    answers to reasoning / maths questions.
#
#    Correct working:
#      60 students, 9 have attendance below 75%  -> 60 - 9 = 51 eligible
#      5 of those 9 get medical exemption        -> 51 + 5 = 56 can write the exam
# ------------------------------------------------------------
print("\n========== 3. Chain-of-thought ==========")

# Two strings inside ( ) next to each other are joined automatically into one string.
q = ("A class has 60 students. 75% attendance is needed. 9 students have below 75%. "
     "5 of them get medical exemption. How many students can write the exam?")
print(llm.invoke(q + " Think step by step, then give the final answer.").content)  # correct answer: 56

# Teaching point: a large model like gpt-oss-120b usually gets this right,
# but LLMs can still make mistakes in maths. Exact calculation is a job
# for an agent's calculator tool (Session 5).


# ------------------------------------------------------------
# 4. Structured output as JSON
#    response_format = {"type": "json_object"} is Groq's "JSON mode".
#    It forces the model to reply with valid JSON, so our program
#    can read the answer like data.
#    Note: in JSON mode the prompt must contain the word "JSON".
# ------------------------------------------------------------
print("\n========== 4. Structured output (JSON) ==========")

llm_json = ChatGroq(
    model=MODEL,
    temperature=0,
    model_kwargs={"response_format": {"type": "json_object"}},  # forces valid JSON output
)

resp = llm_json.invoke(
    "Extract details as JSON with keys name, department, year. "
    "Text: Priya from the ECE department is in her third year.")

print("Raw text from the model:", resp.content)   # the reply is still TEXT (a string)

data = json.loads(resp.content)         # convert the JSON text into a Python dictionary
# data.get("department") reads one key. .get() returns None instead of
# crashing if the model forgot that key.
print(data, "->", data.get("department"))
