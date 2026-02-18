# ============================================================
# EXPERIMENT 1 — PART 1
# Loading Word Vectors & Finding Similar Words
# ============================================================
#
# WHAT THIS PART DOES:
#   1. Downloads a pre-trained Word2Vec model (trained by Google)
#   2. Finds words that are similar to a given word
#   3. Checks how similar two words are (gives a score)
#   4. Finds the odd word out from a group
#
# WHAT IS Word2Vec?
#   - Google trained a model by reading 100 billion words from news articles
#   - It turned every word into a list of 300 numbers
#   - Words used in similar sentences get similar numbers
#   - Example: "dog" and "cat" have similar numbers because
#     people write "I have a dog" and "I have a cat"
#
# ============================================================

import gensim.downloader as api

# ----------------------------------------------------------
# STEP 1: Load the pre-trained model
# ----------------------------------------------------------
# This downloads a 1.6 GB file the first time you run it.
# After that, it loads from your computer (no internet needed).
# The model contains 3 million words, each as 300 numbers.

print("Loading model... (This may take a while)")
model = api.load("word2vec-google-news-300")
print("Model loaded!")

# ----------------------------------------------------------
# STEP 2: Find similar words
# ----------------------------------------------------------
# HOW IT WORKS:
#   - You give it one word (e.g., "king")
#   - It looks through 3 million words
#   - It finds the words whose 300 numbers are closest
#   - Returns the top matches with a score (1.0 = identical)

def find_similar(word):
    try:
        similar_words = model.most_similar(word)
        print(f"\nWords similar to '{word}':")
        for w, score in similar_words[:5]:  # Show top 5
            print(f"  {w}: {score:.4f}")
    except KeyError:
        print(f"'{word}' not found in the vocabulary.")

find_similar("king")

# ----------------------------------------------------------
# STEP 3: Check similarity between two words
# ----------------------------------------------------------
# HOW IT WORKS:
#   - You give it two words
#   - It compares their 300 numbers using "cosine similarity"
#   - Returns a score:
#       1.0  = exactly the same meaning
#       0.5  = somewhat related
#       0.0  = completely unrelated

def check_similarity(word1, word2):
    try:
        similarity = model.similarity(word1, word2)
        print(f"\nSimilarity between '{word1}' and '{word2}': {similarity:.4f}")
    except KeyError as e:
        print(f"Error: {e}")

check_similarity("king", "queen")

# ----------------------------------------------------------
# STEP 4: Find the odd one out
# ----------------------------------------------------------
# HOW IT WORKS:
#   - You give it a list of words
#   - It finds which word is LEAST similar to the others
#   - Example: ["apple", "banana", "grape", "car"]
#     → "car" does not belong (it's not a fruit)

def odd_one_out(words):
    try:
        odd = model.doesnt_match(words)
        print(f"\nOdd one out from {words}: {odd}")
    except KeyError as e:
        print(f"Error: {e}")

odd_one_out(["apple", "banana", "grape", "car"])
