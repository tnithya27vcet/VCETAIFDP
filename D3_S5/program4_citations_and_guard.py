# ============================================================
# Program 4 (Step A4): Citations and a "not found" guard
# ------------------------------------------------------------
# Purpose : Make answers VERIFIABLE (citations) and HONEST
#           (refuse when nothing relevant exists).
#
# How it works:
#   - CITE_PROMPT numbers each retrieved chunk [1], [2], [3] and
#     asks the LLM to write the source number after each fact.
#   - THRESHOLD = 0.0 : if even the BEST re-ranker score (Program 3)
#     is below this, we answer "not found" WITHOUT calling the LLM
#     at all. This saves an API call and stops made-up answers.
#   - answer_with_citations() returns the answer AND the list of
#     sources that were actually cited, e.g. "[1] Examinations, page 3".
#
# Models used:
#   - LLM : openai/gpt-oss-120b on Groq Cloud (needs GROQ_API_KEY)
#   - Embeddings + re-ranker : on your computer (Programs 1 and 3)
#
# Before running:
#   - Run Program 1 first.
#   - Internet connection, and GROQ_API_KEY saved in the .env file.
#
# How to run:
#   python program4_citations_and_guard.py
#
# Expected output:
#   Revaluation fee and deadline -> Rs. 400 and 7 days,
#                                   with [1] Examinations, page 3
#   Who is the principal?        -> "I could not find this in the
#                                   documents." (stopped by the guard)
#   What is the capital of France? -> "I could not find this in the
#                                   documents." (without the guard, the
#                                   model would happily answer "Paris")
#
# Note: THRESHOLD = 0.0 is a sensible starting point, not a measured
#       value. Use Program 5 to tune it.
#
# Program 5 IMPORTS answer_with_citations() from this file.
# ============================================================

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from program3_reranking import retrieve       # fetch 10 -> re-rank -> keep best 3

load_dotenv()                                  # loads GROQ_API_KEY from the .env file

MODEL = "openai/gpt-oss-120b"
llm = ChatGroq(model=MODEL, temperature=0)     # temperature 0: factual, repeatable answers

# Prompt that asks for a [n] source number after each fact
CITE_PROMPT = ChatPromptTemplate.from_template("""You are a helpful assistant for Vellalar Engineering College.
Answer using ONLY the numbered sources below.
After each fact, write the source number in square brackets, for example [1].
If the answer is not in the sources, say: "I could not find this in the documents."
Keep the answer short.

Sources:
{context}

Question: {question}
Answer:""")

NOT_FOUND = "I could not find this in the documents."
THRESHOLD = 0.0      # minimum re-ranker score to trust; tune this with Program 5


def answer_with_citations(question, section=None):
    """Return (answer, list of cited sources) for the question."""
    # 1. Retrieve the best 3 (chunk, score) pairs
    ranked = retrieve(question, section=section)

    # 2. The GUARD, checked BEFORE the LLM is called.
    #    ranked[0][1] is the score of the best chunk.
    if not ranked or ranked[0][1] < THRESHOLD:
        return NOT_FOUND, []

    # 3. Number the chunks [1], [2], [3] so the LLM can cite them
    context = "\n\n".join(f"[{i}] {doc.page_content}"
                          for i, (doc, _) in enumerate(ranked, 1))

    # 4. Ask the LLM on Groq
    reply = llm.invoke(CITE_PROMPT.format(context=context, question=question)).content

    # 5. Map each number back to its section and page (labels from Program 1)
    sources = [f"[{i}] {doc.metadata['section']}, page {doc.metadata['page_no']}"
               for i, (doc, _) in enumerate(ranked, 1)]

    # 6. Keep only the sources the LLM actually cited, e.g. "[1]" appears in the reply
    cited = [s for i, s in enumerate(sources, 1) if f"[{i}]" in reply]
    return reply, cited or sources     # if the model cited nothing, show all retrieved sources


# ------------------------------------------------------------
# Demo. Runs ONLY when you run this file directly, NOT when
# Program 5 imports answer_with_citations().
# ------------------------------------------------------------
if __name__ == "__main__":
    for q in ["What is the revaluation fee and deadline?",
              "Who is the principal of the college?",
              "What is the capital of France?"]:
        reply, cited = answer_with_citations(q)
        print(f"\nQ: {q}\nA: {reply}")
        for s in cited:
            print("   ", s)
