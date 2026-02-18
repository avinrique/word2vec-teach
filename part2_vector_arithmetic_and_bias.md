# Word Vectors — Part 2
## Vector Arithmetic, Analogies, and Bias

---

## Quick Recap from Part 1

- Every word is a list of 50 numbers
- Similar words have similar numbers
- The computer learned this by reading 6 billion words
- It learns **how words are used**, not what they mean

Now comes the fun part.

---

## What is Vector Arithmetic?

Normal math:
```
5 - 3 + 2 = 4
```

Word math:
```
king - man + woman = queen
```

Yes, you can **add and subtract words.** And it actually works.

---

## How Does Word Math Work?

Think of it step by step.

```
king  = royalty + male
man   = male
woman = female
```

So:

```
king - man + woman
= (royalty + male) - (male) + (female)
= royalty + female
= queen
```

You are removing one property and adding another. The computer does this with the 50 numbers — subtract one vector, add another, see what word is closest to the result.

---

## The Picture That Explains Everything

Draw this. It makes everything click.

```
                  queen
                    ●
                    ↑
                    | same direction
                    | same distance
                    |
    woman ●         |         ● king
                    |
                    |
      man ●─────────┘

    ← female                    male →
```

The arrow from **man to king** = the "royalty direction."

The **exact same arrow** from **woman** lands at **queen.**

That is all vector arithmetic does — it moves along a direction.

---

## Real Results We Got

Here are the actual results from running GloVe word vectors.

### Example 1: Gender

```
king - man + woman = ?

1. queen        0.86  ← correct!
2. daughter     0.77
3. prince       0.76
4. throne       0.76
5. princess     0.75
```

The model found "queen" as the top answer. It also found other royalty + female words.

---

### Example 2: Countries and Capitals

```
paris - france + germany = ?

1. berlin       0.92  ← correct!
2. frankfurt    0.82
3. munich       0.81
4. vienna       0.81
5. hamburg      0.80
```

The model learned that "paris is to france" as "berlin is to germany."

Nobody taught it geography. It figured it out from text alone.

---

### Example 3: Verb Tenses

```
walked - walk + eat = ?

1. ate          0.90  ← correct!
2. eaten        0.83
3. fried        0.77
4. eating       0.76
5. cooked       0.76
```

The model learned grammar! "walked is the past of walk" so "ate is the past of eat."

---

### Example 4: Family Relationships

```
son - boy + girl = ?

1. daughter     0.94  ← correct!
2. father       0.90
3. wife         0.90
4. cousin       0.89
5. mother       0.89
```

---

### Example 5: Asian Capitals

```
tokyo - japan + china = ?

1. beijing      0.89  ← correct!
2. taipei       0.86
3. shanghai     0.86
4. seoul        0.83
5. hong         0.81
```

---

### Example 6: Superlatives

```
slow - fast + fastest = ?

1. slowest      0.83  ← correct!
2. slower       0.78
3. faster       0.72
```

---

### Example 7: One That Shows Bias

```
doctor - man + woman = ?

1. nurse        0.84  ← hmm...
2. child        0.78
3. pregnant     0.77
4. mother       0.77
5. patient      0.75
```

We expected "doctor" to stay. But the model said **nurse.**

Why? That is what the next section is about.

---

## What is Bias in Word Vectors?

When we look at the "gender direction" (the difference between woman and man vectors) and measure how each profession scores:

```
nurse        +0.38   ← model says: female word
teacher      +0.18
artist       +0.10
athlete      +0.07
pilot         0.00   ← neutral
writer        0.00
scientist    -0.05
chef         -0.05
engineer     -0.08
actor        -0.08   ← model says: male word
```

### Why Does This Happen?

The model read billions of words written by humans.

In those texts:
- Nurses were more often described as female
- Engineers were more often described as male
- Doctors appeared more often with "he" than "she"

**The model did not decide this. It copied what humans wrote.**

### Why Does This Matter?

Imagine using word vectors in:

| Application | What could go wrong |
|---|---|
| Job search engine | Ranks male applicants higher for "engineer" |
| Resume screening | Associates "nurse" with female applicants only |
| Translation | Translates "doctor" as male in another language |
| Autocomplete | Suggests stereotypical completions |

This is not a made-up problem. This has happened in real AI systems.

### What Can We Do About It?

Researchers have developed methods to **debias** word vectors:
- Identify the "gender direction" in the vector space
- Remove that direction from profession words
- Keep it only where it belongs (like king/queen, he/she)

This is an active area of research. No perfect solution exists yet.

---

## Visualizing Word Clusters

When we take 50 words from 5 categories and plot them on a 2D map (using a method called t-SNE), this is what happens:

```
  Professions ●●●●●         ●●●●● Emotions
  (doctor, nurse,           (happy, sad,
   engineer...)              angry, calm...)


  Animals ●●●●●
  (cat, dog,
   lion, tiger...)


                    Countries ●●●● and Capitals ●●●●
                    (france, germany,   paris, berlin,
                     japan, china...)    tokyo, beijing...)
```

**What this shows:**
- Words from the same category cluster together
- Countries and their capitals stay close
- The model organized 400,000 words into meaningful groups — automatically

---

## Embedding Statistics — The Numbers Behind It All

| What | Value |
|---|---|
| Total words in vocabulary | 400,000 |
| Numbers per word | 50 |
| Total numbers stored | 20,000,000 (20 million) |
| Each number ranges from | -5.46 to +5.31 |
| Average length of a vector | 4.47 |

The entire model is a table with **400,000 rows** (one per word) and **50 columns** (one per property).

---

## Try It Yourself — Exercises

### Exercise 1: Predict the Answer
Before running, guess what the result will be:

```
brother - man + woman = ?
spain - madrid + london = ?
bigger - big + small = ?
```

### Exercise 2: Explain the Similarity
Why do these pairs have these scores?

```
cat and dog      → 0.92   (why so high?)
happy and sad    → 0.69   (why are opposites similar?)
run and jog      → 0.21   (why are synonyms so low?)
```

### Exercise 3: Find the Bias
Try these and see if bias shows up:

```
programmer - man + woman = ?
CEO - man + woman = ?
```

### Exercise 4: Break It
Try to find an analogy that **does not work.** Explain why it failed.

```
good - bad + evil = ?    (does it give "righteous"? probably not)
love - hate + anger = ?  (does it make sense?)
```

Failed examples teach you more than working ones.

---

## Key Terms — Simple Definitions

| Term | What It Means |
|---|---|
| **Word Vector** | A list of 50 numbers that represents one word |
| **The 50 Numbers** | Hidden properties the computer found by reading text — things like "is this alive?", "is this a place?", "is this male or female?" |
| **Cosine Similarity** | A score from -1 to 1 that measures how similar two word vectors are |
| **Vector Arithmetic** | Adding and subtracting word vectors to discover relationships between words |
| **GloVe** | A set of pre-trained word vectors made by Stanford, trained on Wikipedia (6 billion words) |
| **t-SNE** | A method to squish 50 dimensions down to 2 so we can draw a flat picture |
| **Bias** | When the model copies unfair patterns from the training text |
| **Analogy** | A relationship pattern like "king is to queen as man is to woman" |
| **Pre-trained** | Someone already trained the model — we just download and use it |
| **Vocabulary** | The list of all 400,000 words the model knows |

---

## The Three Things to Always Remember

### 1. The Core Idea
> Words that appear in similar sentences get similar vectors.

### 2. The Most Important Lesson
> The model learns how words are **used**, not what they **mean**.

### 3. The Real-World Lesson
> AI copies patterns from data — including the unfair ones. Always check for bias.

---

## What Comes Next?

Now that you understand word vectors, here is what builds on top of them:

| Next Topic | What It Is |
|---|---|
| **Word2Vec** | Another way to create word vectors (uses a neural network) |
| **FastText** | Handles words it has never seen before by looking at parts of words |
| **BERT / GPT** | Modern models that create different vectors for the same word depending on context |
| **Transformers** | The architecture behind ChatGPT, built on ideas that started with word vectors |

Word vectors are the foundation. Everything in modern NLP started here.
