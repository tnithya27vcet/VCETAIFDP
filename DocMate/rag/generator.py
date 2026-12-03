import argparse
import os
import groq
import ollama

from rag.config import (
    GROQ_MODEL,
    INDEX_DIR,
    LLM_PROVIDER,
    MIN_SIMILARITY,
    OLLAMA_MODEL,
    TOP_K,
)
from rag.retriever import HybridRetriever

NOT_FOUND_MSG = "I could not find this in the documents."


def build_messages(question: str, hits: list[dict]) -> list[dict]:
    """Build system and user messages with numbered sources for grounded answering."""
    system_prompt = (
        "You are a helpful academic assistant. Answer the question ONLY using the "
        "numbered sources provided below. Write the source number like [1] after each fact. "
        f'If the sources do not contain the answer, reply with exactly: "{NOT_FOUND_MSG}"'
    )

    formatted_sources = []
    for i, hit in enumerate(hits, start=1):
        formatted_sources.append(
            f"[{i}] ({hit['source']}, page {hit['page']}):\n{hit['text']}"
        )

    user_prompt = "\n\n".join(formatted_sources) + f"\n\nQuestion: {question}"

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def ask_llm(messages: list[dict], provider: str = LLM_PROVIDER) -> str:
    """Send messages to Groq or Ollama and return the response text."""
    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or api_key == "your_key_here":
            raise RuntimeError("Groq API key missing or invalid")
        try:
            client = groq.Groq(api_key=api_key)
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                temperature=0,
            )
            return resp.choices[0].message.content.strip()
        except groq.AuthenticationError as exc:
            raise RuntimeError("Groq API key missing or invalid") from exc
        except groq.APIConnectionError as exc:
            raise RuntimeError("Could not connect to Groq API") from exc
        except Exception as exc:
            raise RuntimeError(f"Groq request failed: {exc}") from exc

    try:
        resp = ollama.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            options={"temperature": 0},
        )
        return resp["message"]["content"].strip()
    except Exception as exc:
        raise RuntimeError("Ollama is not running") from exc


def answer(
    question: str,
    k: int = TOP_K,
    provider: str = LLM_PROVIDER,
) -> tuple[str, list[dict]]:
    """Retrieve relevant chunks and generate a grounded answer with source citations."""
    retriever = HybridRetriever(INDEX_DIR)
    hits = retriever.search(question, k=k)

    if not hits or max(h["similarity"] for h in hits) < MIN_SIMILARITY:
        return NOT_FOUND_MSG, []

    messages = build_messages(question, hits)
    answer_text = ask_llm(messages, provider=provider)
    sources = [{"source": h["source"], "page": h["page"], "text": h["text"]} for h in hits]
    return answer_text, sources


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DocMate grounded answer generator")
    parser.add_argument("question", type=str, help="Question to answer from PDFs")
    args = parser.parse_args()

    ans, srcs = answer(args.question)
    print(ans)
    for i, s in enumerate(srcs, start=1):
        print(f"[{i}] {s['source']}, page {s['page']}")
