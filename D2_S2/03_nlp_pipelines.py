"""
============================================================
Program 3 (Demo 2): Hugging Face pipelines - five NLP tasks
FDP Session 2: NLP and Transformers
============================================================

WHAT THIS PROGRAM DOES
    Hugging Face's pipeline() function gives a ready-to-use,
    pre-trained model in ONE line of code. We use it for five
    different NLP tasks:

    Part | Task                                   | Model family
    -----+----------------------------------------+--------------------------
     1   | Sentiment analysis of student feedback | Encoder (DistilBERT)
     2   | Named Entity Recognition (NER)         | Encoder (BERT)
     3   | Fill in a hidden word (how BERT learnt)| Encoder (DistilBERT)
     4   | Summarisation of a paragraph           | Encoder-decoder (T5)
     5   | Text generation (how GPT learnt)       | Decoder (DistilGPT-2)

HOW TO RUN
    python 03_nlp_pipelines.py
    (The first run is slower while each model loads into memory.)

EXPECTED OUTPUT (approximate)
    - Feedback 1 -> POSITIVE, Feedback 2 -> NEGATIVE, score near 0.99.
      The mixed Feedback 3 may go either way.
    - NER finds Kumar (PER), Anna University (ORG) and Erode (LOC).
      It may also wrongly tag the "." of "Dr." as PER: models make
      small mistakes too.
    - Fill-mask suggests words like "entrance", "final" or "graduation".
    - A one- or two-line summary.
    - Generated text that is grammatical but often off-topic.

KEY POINTS
    - One line of code gives a working NLP model. This is the power
      of pre-training and transfer learning.
    - The mixed feedback shows a limit of models that know only two
      labels (POSITIVE / NEGATIVE).
    - DistilGPT-2 is small (82 million parameters), so its output is
      weak. In Session 3, Llama 3.2 (3 billion parameters) does far better.
============================================================
"""

from transformers import pipeline      # one function for many ready-made NLP tasks


# ==========================================================
# Part 1: Sentiment analysis (encoder model)
# Question answered: is this sentence positive or negative?
# ==========================================================
print("=" * 50)
print("1. SENTIMENT ANALYSIS")
print("=" * 50)

sentiment = pipeline("sentiment-analysis",
                     model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")

feedback = [
    "The lab sessions were very useful and well organised.",   # clearly positive
    "The lecture was too fast and hard to follow.",            # clearly negative
    "The FDP was okay, but the hall was too hot.",             # mixed opinion
]

# The pipeline accepts a list and returns one result per sentence.
# Each result is a dictionary: {'label': 'POSITIVE', 'score': 0.99}
# zip() pairs each sentence with its result so we can print them together.
results = sentiment(feedback)
for f, r in zip(feedback, results):
    # :8s pads the label to 8 characters; :.2f shows 2 decimal places
    print(f"{r['label']:8s} {r['score']:.2f}  {f}")


# ==========================================================
# Part 2: Named Entity Recognition (NER)
# Question answered: which words are names of people,
# organisations or places?
# ==========================================================
print()
print("=" * 50)
print("2. NAMED ENTITY RECOGNITION")
print("=" * 50)

# aggregation_strategy="simple" joins word pieces back into whole names
# (without it, "Anna University" could come back as separate pieces)
ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")

for e in ner("Dr. Kumar from Anna University visited Erode on Monday."):
    # entity_group: PER = person, ORG = organisation, LOC = location, MISC = other
    print(e["entity_group"], "->", e["word"])


# ==========================================================
# Part 3: Fill-mask - how BERT was trained
# BERT learnt language by guessing hidden ([MASK]) words,
# using the words on BOTH sides of the gap.
# ==========================================================
print()
print("=" * 50)
print("3. FILL-MASK (guess the hidden word)")
print("=" * 50)

fill = pipeline("fill-mask", model="distilbert/distilbert-base-uncased")

# The pipeline returns the top guesses, best first. [:3] keeps the top 3.
for r in fill("The students are writing their [MASK] exam today.")[:3]:
    # token_str = the guessed word, score = how confident the model is (0 to 1)
    print(r["token_str"], round(r["score"], 3))


# ==========================================================
# Part 4: Summarisation (encoder-decoder model)
# The encoder reads the whole paragraph; the decoder writes
# a shorter version.
# ==========================================================
print()
print("=" * 50)
print("4. SUMMARISATION")
print("=" * 50)

summarizer = pipeline("summarization", model="google-t5/t5-small")

article = ("The college will conduct a four-day faculty development programme on "
           "generative AI from 30 November. Faculty members will learn machine "
           "learning, transformers, retrieval-augmented generation and agentic AI "
           "through hands-on sessions using open-source tools. Each session "
           "includes a live demo and a practical task.")

# Lengths are measured in TOKENS, not words.
#   max_length=40        : the summary is at most 40 tokens long
#   min_length=10        : and at least 10 tokens long
#   max_new_tokens=None  : switches off the model's built-in limit (256),
#                          so our max_length is used without a warning
# The result is a list with one dictionary; [0]["summary_text"] gets the text.
# (T5 writes in lowercase and puts a space before "." - this is normal for t5-small.)
print(summarizer(article, max_length=40, min_length=10,
                 max_new_tokens=None)[0]["summary_text"])


# ==========================================================
# Part 5: Text generation - how GPT was trained
# GPT learnt by predicting the NEXT word, using only the
# words that came BEFORE it.
# ==========================================================
print()
print("=" * 50)
print("5. TEXT GENERATION")
print("=" * 50)

generator = pipeline("text-generation", model="distilbert/distilgpt2")

# max_new_tokens=30 : add at most 30 new tokens after the prompt
# do_sample=True    : pick words with some randomness, so the output
#                     is different every time you run the program
print(generator("Artificial intelligence in education will",
                max_new_tokens=30, do_sample=True)[0]["generated_text"])
