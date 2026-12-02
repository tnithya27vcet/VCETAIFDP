"""
============================================================
Program 2 (Demo 1): How models see text - tokenization
FDP Session 2: NLP and Transformers
============================================================

WHAT THIS PROGRAM DOES
    A model cannot read words directly. It first breaks the text
    into small pieces called TOKENS, then turns each token into a
    number called a TOKEN ID.

    This program loads the tokenizers of two famous models,
    BERT and GPT-2, and shows:
      1. how each one splits the same sentences into tokens
      2. the token IDs (the numbers the model actually receives)

HOW TO RUN
    python 02_tokenization.py

EXPECTED OUTPUT
    For each of the three sentences: a BERT token list and a
    GPT-2 token list. Then a list of token IDs and the tokens
    they stand for.

WHAT TO NOTICE
    - Common words stay whole. Rare words such as "Vellalar" or
      "Tokenization" are split into smaller pieces.
    - BERT marks a piece that continues a word with "##"
      (for example: 'token', '##ization').
    - GPT-2 shows "Ġ" for a space before a word.
    - BERT adds two special tokens: [CLS] at the start and
      [SEP] at the end (see the last line of output).
    - Different models use different tokenizers, so the same
      sentence can give a different number of tokens. This matters
      because LLM limits (and prices) are counted in tokens.
============================================================
"""

# AutoTokenizer picks the correct tokenizer for any model name
from transformers import AutoTokenizer

# ---------- Step 1: Load two tokenizers ----------
# These are small files (downloaded in Program 1).
bert_tok = AutoTokenizer.from_pretrained("bert-base-uncased")   # BERT  = encoder model ("uncased" = lowercases text)
gpt_tok  = AutoTokenizer.from_pretrained("gpt2")                # GPT-2 = decoder model

# ---------- Step 2: Sentences to test ----------
# Chosen to include common words, a rare word and proper nouns
texts = [
    "The students attended the workshop.",               # all common words
    "Unbelievable! Tokenization handles rare words.",    # long / rare words
    "Vellalar Engineering College, Erode",               # proper nouns
]

# ---------- Step 3: Show how each tokenizer splits each sentence ----------
for t in texts:
    print("TEXT :", t)
    print("BERT :", bert_tok.tokenize(t))   # '##' marks a piece that continues the previous word
    print("GPT-2:", gpt_tok.tokenize(t))    # 'Ġ' marks a space before a word
    print("Number of tokens -> BERT:", len(bert_tok.tokenize(t)),
          "| GPT-2:", len(gpt_tok.tokenize(t)))
    print()

# ---------- Step 4: Tokens become numbers (IDs) ----------
# Calling the tokenizer directly returns a dictionary.
# "input_ids" holds the list of numbers that goes into the model.
enc = bert_tok("The students attended the workshop.")
print("Token IDs     :", enc["input_ids"])     # what the model actually receives

# Convert the numbers back to tokens to see what each ID means.
# Note the extra [CLS] (start) and [SEP] (end) tokens added by BERT.
print("Back to tokens:", bert_tok.convert_ids_to_tokens(enc["input_ids"]))
