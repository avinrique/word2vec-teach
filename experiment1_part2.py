# ============================================================
# EXPERIMENT 1 — PART 2
# Word Vector Arithmetic (The Fun Part)
# ============================================================
#
# WHAT THIS PART DOES:
#   - Performs math with words: king - man + woman = queen
#   - Tests multiple analogies at once
#   - Shows results in a summary table
#
# HOW WORD MATH WORKS:
#   Think of it like this:
#     king  = royalty + male
#     man   = male
#     woman = female
#
#   So: king - man + woman
#     = (royalty + male) - (male) + (female)
#     = royalty + female
#     = queen!
#
#   The computer does this by subtracting and adding
#   the 300 numbers of each word.
#
# ============================================================

import gensim.downloader as api

# Load the model (same model as Part 1)
print("Loading model... (This may take a while)")
model = api.load("word2vec-google-news-300")
print("Model loaded!")

# ----------------------------------------------------------
# STEP 5: Word Arithmetic
# ----------------------------------------------------------
# HOW IT WORKS:
#   model.most_similar(positive=[word1, word2], negative=[word3])
#
#   This calculates: word1 - word3 + word2
#   Then finds the closest real word to that result.
#
#   positive = words to ADD
#   negative = words to SUBTRACT

def word_arithmetic(word1, word2, word3):
    try:
        result = model.most_similar(positive=[word1, word2], negative=[word3])
        print(f"\n'{word1}' - '{word3}' + '{word2}' = '{result[0][0]}' (Most similar word)")
    except KeyError as e:
        print(f"Error: {e}")

# Test 1: king - man + woman = ?  (Expected: queen)
# The "male" part of king is removed, "female" is added → queen
word_arithmetic("king", "woman", "man")

# Test 2: paris - france + germany = ?  (Expected: berlin)
# The "france" part of paris is removed, "germany" is added → berlin
word_arithmetic("Paris", "Germany", "France")

# Test 3: walked - walk + swim = ?  (Expected: swam)
# The "present tense" is removed, so only "past tense" direction remains
word_arithmetic("walked", "swim", "walk")

# Test 4: bigger - big + small = ?  (Expected: smaller)
# The "base form" is removed, so only "comparative" direction remains
word_arithmetic("bigger", "small", "big")

# ----------------------------------------------------------
# STEP 6: Summary Table — Test Many Analogies at Once
# ----------------------------------------------------------
# This runs multiple analogies and shows if the model got them right.

analogies = [
    # (word1,    word2,     word3,     expected answer)
    ("king",    "woman",   "man",     "queen"),
    ("Paris",   "Germany", "France",  "Berlin"),
    ("walked",  "swim",    "walk",    "swam"),
    ("bigger",  "small",   "big",     "smaller"),
    ("son",     "woman",   "man",     "daughter"),
    ("Tokyo",   "China",   "Japan",   "Beijing"),
]

print("\n" + "=" * 60)
print("ANALOGY SUMMARY TABLE")
print("=" * 60)
print(f"  {'Equation':<35} {'Expected':<12} {'Got':<12} {'Match?'}")
print(f"  {'--------':<35} {'--------':<12} {'---':<12} {'------'}")

for w1, w2, w3, expected in analogies:
    try:
        result = model.most_similar(positive=[w1, w2], negative=[w3])
        got = result[0][0]
        match = "Yes" if got.lower() == expected.lower() else "No"
        equation = f"{w1} - {w3} + {w2}"
        print(f"  {equation:<35} {expected:<12} {got:<12} {match}")
    except KeyError as e:
        print(f"  Error: {e}")

print("\n" + "=" * 60)
print("EXPERIMENT 1 COMPLETE")
print("=" * 60)
