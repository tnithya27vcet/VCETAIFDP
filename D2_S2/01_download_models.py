"""
============================================================
Program 1: Log in to Hugging Face and download all models
FDP Session 2: NLP and Transformers
Vellalar Engineering College
============================================================

WHAT THIS PROGRAM DOES
    1. Reads your Hugging Face API key (access token) from the
       .env file in this folder and logs in. (Optional - see below.)
    2. Downloads every model used in Session 2 (about 1.7 GB) into
       the local cache folder on this laptop.

    All models are FREE and OPEN SOURCE. They run on this laptop's
    CPU. No paid service is used, and after this program finishes
    every other program works OFFLINE.

WHY LOG IN WITH AN API KEY?
    The models are public, so the key is NOT required. But when 30
    systems download at the same time, Hugging Face may slow down or
    block anonymous downloads. Logged-in downloads are faster and
    more reliable. The key is free and costs nothing to use here.

BEFORE YOU RUN
    1. (Optional) Create a free account at https://huggingface.co
       and a "Read" token at https://huggingface.co/settings/tokens
    2. (Optional) Paste the key in the .env file:
           HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxx
    3. Install the libraries (once):
           pip install -r requirements-session2.txt

HOW TO RUN
    python 01_download_models.py
    (Needs internet. Run once per system, ideally the day before.)

EXPECTED OUTPUT
    Logged in to Hugging Face as: <your username>
    progress bars for each download, then:
    All Session 2 models downloaded.

TIPS
    - To save bandwidth, download on one system and copy the cache
      folder to the other systems:
        Linux / macOS : ~/.cache/huggingface
        Windows       : %USERPROFILE%\\.cache\\huggingface
    - Your API key is like a password. Never put it directly in a
      .py file, and never share or upload the .env file.
============================================================
"""

import os                                     # to read environment variables

from dotenv import load_dotenv                # reads the .env file
from huggingface_hub import login, whoami     # Hugging Face login tools
from transformers import AutoTokenizer, pipeline        # Hugging Face model loaders
from sentence_transformers import SentenceTransformer   # sentence-embedding models


# ==========================================================
# Step 1: Log in with the API key from .env (optional)
# ==========================================================
# load_dotenv() copies every "NAME=value" line from .env into the
# program's environment variables. We look for .env in the same
# folder as this program, so it works from any terminal folder.
env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(env_path)

hf_token = os.getenv("HF_TOKEN")              # None (or "") if no key is given

# Offline mode is on when HF_HUB_OFFLINE=1 was typed in the terminal
# (export HF_HUB_OFFLINE=1 on Mac/Linux, set HF_HUB_OFFLINE=1 on Windows).
offline = os.getenv("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes")

if offline:
    # Logging in needs the internet, so skip it. The models are
    # loaded from this computer's cache instead.
    print("Offline mode - skipping login, using the models on this computer.")
elif hf_token:
    try:
        # login() saves the key on this computer, so every download
        # (here and in Programs 02 to 06) uses it automatically.
        login(token=hf_token)
        print("Logged in to Hugging Face as:", whoami(token=hf_token)["name"])
    except Exception as error:
        # No internet, or a wrong key. Public models still work,
        # so show the reason and carry on without logging in.
        print("Could not log in to Hugging Face - continuing without login.")
        print("Reason:", error)
else:
    # No key: public models still download, just without logging in.
    print("No API key in .env - downloading without logging in.")


# ==========================================================
# Step 2: Download each open-source model
# ==========================================================
# Loading a model once is enough: Hugging Face downloads it the first
# time and saves it in the cache. Next time it loads from the cache.

print("\nDownloading tokenizers ...")
AutoTokenizer.from_pretrained("bert-base-uncased")      # BERT tokenizer   (Program 2)
AutoTokenizer.from_pretrained("gpt2")                   # GPT-2 tokenizer  (Program 2)

print("\nDownloading pipeline models ...")
# Sentiment analysis: is a sentence POSITIVE or NEGATIVE?   (Program 3)
pipeline("sentiment-analysis",
         model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")

# Named Entity Recognition: find people, places, organisations   (Program 3)
pipeline("ner", model="dslim/bert-base-NER")

# Fill-mask: guess a hidden word in a sentence   (Program 3)
pipeline("fill-mask", model="distilbert/distilbert-base-uncased")

# Summarisation: make a long paragraph short   (Program 3)
pipeline("summarization", model="google-t5/t5-small")

# Text generation: continue a sentence word by word   (Program 3)
pipeline("text-generation", model="distilbert/distilgpt2")

print("\nDownloading the sentence-embedding model ...")
# Turns a sentence into 384 numbers   (Programs 4, 5 and 6)
SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("\nAll Session 2 models downloaded.")
