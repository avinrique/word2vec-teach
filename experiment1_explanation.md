# EXPERIMENT 1 — Pre-trained Word Vectors

## Explore word relationships using vector arithmetic

---

# PART 1 — Loading Word Vectors & Finding Similar Words

## What does Part 1 do?

| Step | What it does | Function used |
|------|-------------|---------------|
| Step 1 | Loads a pre-trained model (Google News Word2Vec) | `api.load()` |
| Step 2 | Finds words similar to a given word | `find_similar()` |
| Step 3 | Gives a similarity score between two words | `check_similarity()` |
| Step 4 | Finds the odd word out from a list | `odd_one_out()` |

---

## Code — Part 1

```python
import gensim.downloader as api

# STEP 1: Load the model
print("Loading model... (This may take a while)")
model = api.load("word2vec-google-news-300")
print("Model loaded!")
```

**What is happening here?**
- `gensim` is a Python library for working with word vectors
- `api.load()` downloads a model trained by Google
- The model read **100 billion words** from Google News
- It turned **3 million words** into lists of **300 numbers** each
- First run downloads 1.6 GB. After that it loads from your computer.

---

```python
# STEP 2: Find similar words
def find_similar(word):
    try:
        similar_words = model.most_similar(word)
        print(f"\nWords similar to '{word}':")
        for w, score in similar_words[:5]:
            print(f"  {w}: {score:.4f}")
    except KeyError:
        print(f"'{word}' not found in the vocabulary.")

find_similar("king")
```

**What is happening here?**
- `model.most_similar("king")` → searches all 3 million words
- Finds the words whose 300 numbers are closest to "king"
- Returns a list of (word, score) pairs
- Score is between 0 and 1. Higher = more similar.
- `[:5]` means show only the top 5 results
- `try/except` handles the case where a word is not in the vocabulary

---

```python
# STEP 3: Check similarity between two words
def check_similarity(word1, word2):
    try:
        similarity = model.similarity(word1, word2)
        print(f"\nSimilarity between '{word1}' and '{word2}': {similarity:.4f}")
    except KeyError as e:
        print(f"Error: {e}")

check_similarity("king", "queen")
```

**What is happening here?**
- `model.similarity("king", "queen")` → compares the two word vectors
- Uses **cosine similarity** (measures the angle between two arrows)
- Returns one number:

| Score | Meaning |
|-------|---------|
| Close to 1.0 | Very similar (cat & dog) |
| Close to 0.5 | Somewhat related (cat & car) |
| Close to 0.0 | Not related at all |

---

```python
# STEP 4: Find the odd one out
def odd_one_out(words):
    try:
        odd = model.doesnt_match(words)
        print(f"\nOdd one out from {words}: {odd}")
    except KeyError as e:
        print(f"Error: {e}")

odd_one_out(["apple", "banana", "grape", "car"])
```

**What is happening here?**
- `model.doesnt_match()` → looks at all words in the list
- Finds which word is **least similar** to the group average
- "apple", "banana", "grape" are all fruits → their vectors are close
- "car" is very different → it is the odd one out

---

## Output — Part 1

```
Loading model... (This may take a while)
Model loaded!

Words similar to 'king':
  kings: 0.7138
  queen: 0.6511
  monarch: 0.6413
  crown_prince: 0.6204
  prince: 0.6160

Similarity between 'king' and 'queen': 0.6511

Odd one out from ['apple', 'banana', 'grape', 'car']: car
```

**Reading the output:**
- "kings" is most similar to "king" (just the plural form, score 0.71)
- "queen" is second (score 0.65) — related by royalty
- The model correctly picked "car" as the odd one out from fruits

---
---

# PART 2 — Word Vector Arithmetic (The Fun Part)

## What does Part 2 do?

| Step | What it does | Function used |
|------|-------------|---------------|
| Step 5 | Does math with words (king - man + woman = queen) | `word_arithmetic()` |
| Step 6 | Tests many analogies and shows a summary table | loop with `most_similar()` |

---

## How Does Word Math Work?

Think of each word as carrying hidden meanings:

```
king  = royalty + male
man   = male
woman = female
```

So when we calculate:

```
king - man + woman
= (royalty + male) - (male) + (female)
= royalty + female
= queen
```

The computer does this with the 300 numbers:
1. Take the 300 numbers of "king"
2. Subtract the 300 numbers of "man"
3. Add the 300 numbers of "woman"
4. Look for the word whose 300 numbers are closest to the result

**That word is "queen".**

---

## Code — Part 2

```python
# STEP 5: Word Arithmetic
def word_arithmetic(word1, word2, word3):
    try:
        result = model.most_similar(positive=[word1, word2], negative=[word3])
        print(f"\n'{word1}' - '{word3}' + '{word2}' = '{result[0][0]}'")
    except KeyError as e:
        print(f"Error: {e}")

word_arithmetic("king", "woman", "man")   # king - man + woman = queen
```

**What is happening here?**
- `positive=[word1, word2]` → these vectors are **added**
- `negative=[word3]` → this vector is **subtracted**
- So it calculates: word1 + word2 - word3
- `result[0][0]` → the first result's word (the best match)

---

```python
# STEP 6: Test many analogies at once
analogies = [
    ("king",    "woman",   "man",     "queen"),
    ("Paris",   "Germany", "France",  "Berlin"),
    ("walked",  "swim",    "walk",    "swam"),
    ("bigger",  "small",   "big",     "smaller"),
    ("son",     "woman",   "man",     "daughter"),
    ("Tokyo",   "China",   "Japan",   "Beijing"),
]

for w1, w2, w3, expected in analogies:
    result = model.most_similar(positive=[w1, w2], negative=[w3])
    got = result[0][0]
    match = "Yes" if got.lower() == expected.lower() else "No"
    print(f"  {w1} - {w3} + {w2} = {got}  (Expected: {expected})  Match: {match}")
```

**What is happening here?**
- We test 6 different analogies in a loop
- Each analogy has: word1, word2, word3, and the expected answer
- The model calculates: word1 - word3 + word2
- We check if the model's answer matches what we expected

---

## Output — Part 2

```
'king' - 'man' + 'woman' = 'queen' (Most similar word)
'Paris' - 'France' + 'Germany' = 'Berlin' (Most similar word)
'walked' - 'walk' + 'swim' = 'swam' (Most similar word)
'bigger' - 'big' + 'small' = 'smaller' (Most similar word)

============================================================
ANALOGY SUMMARY TABLE
============================================================
  Equation                            Expected     Got          Match?
  --------                            --------     ---          ------
  king - man + woman                  queen        queen        Yes
  Paris - France + Germany            Berlin       Berlin       Yes
  walked - walk + swim                swam         swam         Yes
  bigger - big + small                smaller      smaller      Yes
  son - man + woman                   daughter     daughter     Yes
  Tokyo - Japan + China               Beijing      Beijing      Yes

============================================================
EXPERIMENT 1 COMPLETE
============================================================
```

**Reading the output:**
- The model got **all 6 analogies correct**
- It learned gender (king→queen), geography (Paris→Berlin), grammar (walked→swam), comparatives (bigger→smaller), family (son→daughter), and Asian capitals (Tokyo→Beijing)
- Nobody taught the model these rules. It figured them out from reading text.

---
---

# What Each Line of Code Does — Quick Reference

## Part 1 Functions

| Code | What it does |
|------|-------------|
| `import gensim.downloader as api` | Loads the gensim library |
| `api.load("word2vec-google-news-300")` | Downloads and loads the Google News model |
| `model.most_similar("king")` | Returns the 10 most similar words to "king" |
| `model.similarity("king", "queen")` | Returns a number (0 to 1) showing how similar two words are |
| `model.doesnt_match(["apple", "banana", "car"])` | Returns the word that doesn't belong |
| `[:5]` | Take only the first 5 items from a list |
| `score:.4f` | Show the score with 4 decimal places |
| `try / except KeyError` | Handle the case where a word is not in the model |

## Part 2 Functions

| Code | What it does |
|------|-------------|
| `model.most_similar(positive=[...], negative=[...])` | Adds positive words, subtracts negative words, finds closest match |
| `result[0][0]` | Gets the first result's word (the best answer) |
| `result[0][1]` | Gets the first result's score |
| `got.lower() == expected.lower()` | Compares words ignoring uppercase/lowercase |

---

# Key Concepts — Simple Explanations

| Concept | Simple Explanation |
|---------|-------------------|
| **Word Vector** | A word turned into 300 numbers |
| **Word2Vec** | A model by Google that creates word vectors by reading news articles |
| **Pre-trained** | Already trained. We just download and use it. |
| **Cosine Similarity** | A score (0 to 1) that says how similar two word vectors are |
| **most_similar()** | Finds words with the closest vectors |
| **Vector Arithmetic** | Adding and subtracting word vectors to solve analogies |
| **Positive words** | Words whose vectors are added |
| **Negative words** | Words whose vectors are subtracted |
| **doesnt_match()** | Finds which word is least similar to the group |
| **Vocabulary** | All 3 million words the model knows |

---

# Why Does This Work?

1. **Google read 100 billion words** from news articles
2. Words that appear in similar sentences got **similar numbers**
3. Relationships between words became **consistent directions**
   - The direction from "man" to "king" is the **same** as "woman" to "queen"
   - The direction from "France" to "Paris" is the **same** as "Japan" to "Tokyo"
4. So when we do king - man + woman, we are moving along the **gender direction**
5. The math lands us near "queen" because that's where royalty + female lives

**The model learned language patterns automatically. No human told it the rules.**
