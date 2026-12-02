"""
Program 1: Setup check
Purpose: confirm the Session 1 libraries are installed and an LLM responds -
         local Ollama if it is running, otherwise Groq (cloud) using the key in .env.

Run:  python program1_setup_check.py
"""

import os
import json
import urllib.request

# Import only the libraries used in Session 1 (see requirements-session1.txt).
# If any import fails, that library still needs to be installed.
import numpy
import pandas
import sklearn
import torch
from dotenv import load_dotenv

OLLAMA_URL = "http://localhost:11434"   # default address of `ollama serve`
OLLAMA_MODEL = "llama3.2:3b"            # local model (download with: ollama pull llama3.2:3b)
GROQ_MODEL = "openai/gpt-oss-120b"      # cloud model on Groq


def ollama_ready():
    """Option 1: is Ollama running with the model downloaded?"""
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=2) as r:
            models = [m["name"] for m in json.load(r)["models"]]
    except Exception:
        return False                        # Ollama not installed or not running
    if OLLAMA_MODEL not in models:
        print(f"Ollama is running but '{OLLAMA_MODEL}' is not downloaded. "
              f"Run: ollama pull {OLLAMA_MODEL}")
        return False
    return True


def main():
    # Print the installed version of each library.
    print("NumPy        :", numpy.__version__)     # numerical arrays
    print("pandas       :", pandas.__version__)    # tables / DataFrames
    print("scikit-learn :", sklearn.__version__)   # classical machine learning
    print("PyTorch      :", torch.__version__)     # deep learning
    print()

    if ollama_ready():
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model=OLLAMA_MODEL)
        print("LLM provider : Ollama (local)")
        print("Model        :", OLLAMA_MODEL)
    else:
        # Option 2: otherwise use Groq with the key from .env
        load_dotenv()                           # reads GROQ_API_KEY from the .env file
        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError("No LLM available: Ollama is not running and GROQ_API_KEY "
                               "is not set in the .env file next to this script.")
        from langchain_groq import ChatGroq
        llm = ChatGroq(model=GROQ_MODEL)
        print("LLM provider : Groq (cloud)")
        print("Model        :", GROQ_MODEL)

    # Send one short test message. A reply proves the LLM connection works.
    print("Reply        :", llm.invoke("Reply with: Setup OK").content)


if __name__ == "__main__":
    main()
