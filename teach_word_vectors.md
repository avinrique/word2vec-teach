# Teaching Word Vectors — A Simple Guide

---

## The One Sentence That Explains Everything

> **Words that appear in similar sentences end up with similar numbers.**

That's the whole idea. Everything else just builds on this.

---

## Before You Start — What is a Word Vector?

Imagine giving every word a **score card** with 50 numbers.

Words with similar score cards are similar words.

```
           Fluffy?   Pet?   Wild?
dog           8        9      1
cat           7        9      2
lion          6        0     10
pizza         0        0      0
```

The computer figures out the best scores automatically by reading billions of sentences.
That list of numbers = the word vector.

---

## Lesson 1 — The Fridge Analogy

Ask your student:

> "Where do you keep ketchup?"
> "Where do you keep mustard?"
> "Where do you keep a hammer?"

**Ketchup and mustard are both in the fridge — so they are similar.**
**The hammer is in the garage — so it is different.**

Words work the same way.

- "I have a **dog**" and "I have a **cat**" — same kind of sentence
- So dog and cat end up similar
- Nobody writes "I have a **justice**" — so justice ends up very different

The computer just notices which words appear together. That's it.

---

## Lesson 2 — Similarity Scores

Every pair of words gets a similarity score between -1 and 1.

| Score | Meaning |
|---|---|
| Close to **1.0** | Very similar |
| Close to **0.0** | Not related |
| Close to **-1.0** | Opposite |

### Real Examples from GloVe

```
cat   and  dog     →  0.92   very similar
cat   and  car     →  0.36   a little related
cat   and  justice →  0.05   nothing in common
```

### The Surprising One

```
happy  and  sad  →  0.69   (this seems wrong — why is it high?)
```

**Ask your student:** *Why would happy and sad score so high?*

Let them think. Then explain:

> People write "I feel **happy**" and "I feel **sad**" — same sentence structure.
> The computer sees them used the same way, so it thinks they are similar.
> It does not know they mean opposite things. It only sees how they are used.

**Key lesson: the model learns usage, not meaning.**

---

## Lesson 3 — The Magic Trick

Run these live and ask the student to **guess before running.**

```python
king - man + woman = ?
```

They will guess **queen**. Run it. They are right.

```python
paris - france + germany = ?
```

They will guess **berlin**. Run it. They are right.

```python
walked - walk + eat = ?
```

They will guess **ate**. Run it. They are right.

Then explain it with a simple picture.

---

## Lesson 4 — Draw This on Paper

Draw this diagram. Do not skip this step.

```
        queen
          ●
          |
        woman           king
          ●               ●
  ←───────────────────────────────→
     female                  male
          man
           ●
```

Point to the arrow from `man → king` and say:

> "This arrow means royalty. It points right and up."

Now draw the **same arrow** starting from `woman` and say:

> "If I move woman in the same direction, I land on queen."

**That is all the math is doing.**

```
king - man + woman = queen
```

means: *Start at king. Remove the male part. Add the female part. Arrive at queen.*

---

## Lesson 5 — Let Them Break It

Ask them to invent an analogy that **fails.**

```python
good - bad + evil = ?    # probably something weird
hot  - cold + freezing = ?
```

When it fails, ask why.

This teaches more than 10 working examples because they have to **think about what the model actually knows.**

Common reasons it fails:
- The word is too abstract
- The relationship is not consistent in text
- The 50 numbers did not capture that pattern

---

## Lesson 6 — The Bias Moment

Show them this result.

```
Gender direction (woman - man):

nurse      +0.38    model thinks: female word
teacher    +0.18    model thinks: slightly female
engineer   -0.08    model thinks: slightly male
actor      -0.08    model thinks: male word
```

Ask them:

> "Did the computer decide engineers are male and nurses are female?"

Answer:

> No. It read millions of articles written by humans.
> Humans wrote that way. The model just copied what it saw.
> This is called **bias** — and it is a real problem in AI.

Then ask:

> "If this model was used to filter job applications, what would happen?"

Let them figure it out. This connects word vectors to the real world.

---

## Lesson 7 — Write It Yourself

Have them write just these two functions using numpy.

```python
import numpy as np

# Step 1 — how similar are two words?
def similarity(word1, word2, word2idx, matrix):
    v1 = matrix[word2idx[word1]]
    v2 = matrix[word2idx[word2]]
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

# Step 2 — what word is closest to this vector?
def closest_word(vec, words, matrix):
    scores = matrix @ vec / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(vec))
    return words[np.argmax(scores)]

# Now do king - man + woman by hand
king  = matrix[word2idx["king"]]
man   = matrix[word2idx["man"]]
woman = matrix[word2idx["woman"]]

result = king - man + woman
print(closest_word(result, words, matrix))
# Output: queen
```

When they see `queen` printed by code **they wrote**, it clicks permanently.

---

## The 6-Day Plan

| Day | Activity | What They Learn |
|---|---|---|
| **1** | Fridge analogy. Show magic trick. Let them guess. | Words are locations. Similar words live close together. |
| **2** | Draw the king/queen diagram on paper. | Relationships are directions, not just distances. |
| **3** | Show similarity scores. Discuss the happy/sad result. | The model learns usage, not meaning. |
| **4** | Show bias results. Have an open discussion. | AI reflects the data it was trained on. |
| **5** | They write similarity and closest_word themselves. | How it works under the hood. |
| **6** | They invent 5 analogies, test them, explain results. | Deep understanding through experimentation. |

---

## Three Things to Repeat Every Lesson

**1. The core idea**
> "Words that appear in similar sentences get similar vectors."

**2. The most important lesson**
> "The model learns usage, not meaning."

**3. The teaching rule**
> "Try it before I explain it."

Prediction followed by surprise creates real understanding.
Explanation without curiosity is just memorization.

---

## Quick Reference — Key Terms Simply Explained

| Term | Simple Explanation |
|---|---|
| **Word Vector** | A list of 50 numbers that represents a word |
| **Similarity** | How close two words are — measured between 0 and 1 |
| **Cosine Similarity** | The formula used to measure closeness — compares direction, not size |
| **Vector Arithmetic** | Adding and subtracting word vectors to find relationships |
| **GloVe** | A pre-trained set of word vectors trained on Wikipedia |
| **t-SNE** | A method to squeeze 50 dimensions down to 2 so we can draw a picture |
| **Bias** | When the model reflects unfair patterns from the training data |

---

## The Goal

The student does not need to memorize formulas.

They need to reach the point where they can look at any result — expected or weird — and explain **why** it happened.

That is real understanding.
