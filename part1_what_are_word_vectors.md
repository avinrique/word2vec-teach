# Word Vectors — Part 1
## What Are They and How Do They Work?

---

## What Problem Are We Solving?

Computers only understand numbers. They don't understand words.

So how do we make a computer understand that **"dog"** and **"cat"** are similar but **"dog"** and **"airplane"** are not?

**Answer:** We turn every word into a list of numbers. Similar words get similar numbers.

That list of numbers is called a **word vector**.

---

## What Does a Word Vector Look Like?

Every word becomes a row of **50 numbers.** Here is a tiny peek at the real vector for "king":

```
king → [0.50, 0.68, -0.59, 0.33, 0.45, -0.89, 0.17, ... 50 numbers total]
```

You don't need to read those numbers. The computer reads them. All you need to know:

> **Two words with similar number lists = similar words.**

---

## Wait — What Are Those 50 Numbers?

This is the question everyone asks. Here is the simple answer.

Think of it like this. Imagine you are describing every word using **50 hidden properties.**

No one chose these properties. The computer discovered them by reading **6 billion words** from Wikipedia and news articles.

But if we could peek inside, some of those 50 properties might look like:

```
Property 1:   How "alive" is this thing?       dog = 9, rock = 1
Property 2:   Is this related to royalty?       king = 10, table = 0
Property 3:   Is this a place?                  paris = 9, happy = 0
Property 4:   Is this an emotion?               sad = 8, chair = 0
Property 5:   Is this male or female?           queen = -4, king = 4
...
Property 50:  (something the computer found useful but hard for us to name)
```

**Important:**
- We did NOT choose these 50 properties
- The computer figured them out on its own
- Some properties make sense to us (alive, place, emotion)
- Some properties are hard to explain in words — but the computer finds them useful

Think of it like how you judge people. You use many signals — face, voice, clothes, words, posture. You can't list all of them. But your brain combines them automatically. Word vectors work the same way — 50 signals combined into one judgment.

---

## How Does the Computer Learn These Numbers?

Here is the key idea:

> **Words that appear in similar sentences get similar numbers.**

The computer reads billions of sentences:

```
"I took my dog to the park"
"I took my cat to the park"
"I took my hamster to the park"
```

It notices: dog, cat, and hamster appear in the **same spot** in similar sentences.

So it gives them **similar numbers.**

Nobody ever tells the computer "dog and cat are both pets." It figures that out by seeing them used the same way, millions of times.

---

## The Fridge Analogy

Think about your kitchen.

| Item | Where you keep it |
|---|---|
| Ketchup | Fridge |
| Mustard | Fridge |
| Soy sauce | Fridge |
| Hammer | Toolbox |

Ketchup and mustard are similar — **because they live in the same place.**

Words are the same. Dog and cat are similar — **because they live in the same sentences.**

---

## How Do We Measure Similarity?

We use something called **cosine similarity.**

Don't worry about the math. Just know:

| Score | What it means | Example |
|---|---|---|
| **0.9 - 1.0** | Almost the same thing | cat/dog = 0.92 |
| **0.6 - 0.9** | Clearly related | king/queen = 0.78 |
| **0.3 - 0.6** | A little related | france/berlin = 0.57 |
| **0.0 - 0.3** | Not really related | run/ocean = 0.37 |

### Real Results from GloVe (What We Actually Got)

```
cat    ↔  dog       0.92   Almost the same thing
man    ↔  woman     0.89   Very similar
king   ↔  queen     0.78   Clearly related
france ↔  paris     0.80   Country and its capital
happy  ↔  sad       0.69   Wait... why is this high?
cat    ↔  car       0.36   A little related (both things you own?)
run    ↔  jog       0.21   Surprisingly low
```

---

## Two Surprising Results Explained

### Surprise 1: Happy and Sad Score High (0.69)

They are opposites! Why are they similar?

Because people write:
- "I feel **happy** today"
- "I feel **sad** today"
- "She looked **happy**"
- "She looked **sad**"

Same sentence. Same position. So the computer thinks: these words are used the same way.

> **The model learns HOW words are used, not WHAT they mean.**

This is the most important thing to remember.

### Surprise 2: Run and Jog Score Low (0.21)

They mean almost the same thing! Why are they different?

Because "run" appears in many different contexts:
- "run a company"
- "run for president"
- "run a program"
- "go for a run"

"Jog" only means one thing — physical exercise. So their contexts are very different.

> **Words with multiple meanings get spread across many different contexts, making them less similar to any one synonym.**

---

## What Is GloVe?

**GloVe** = Global Vectors for Word Representation

It is a pre-trained model made by Stanford University in 2014.

| Fact | Detail |
|---|---|
| Training data | Wikipedia + news articles |
| Total words read | 6 billion |
| Vocabulary size | 400,000 unique words |
| Vector size | 50 numbers per word (we used the small version) |
| Larger versions | 100, 200, or 300 numbers per word |

"Pre-trained" means someone already did the hard work. We just download the result and use it.

---

## Finding Neighbors

When we search for the **most similar words** to a given word, here is what the model returns:

### Most similar to "king"
```
1. prince       0.82
2. queen        0.78
3. emperor      0.77
4. son          0.77
5. kingdom      0.75
```

All royalty-related words. The model grouped them together.

### Most similar to "python"
```
1. reticulated  0.69   (type of python snake)
2. spamalot     0.66   (Monty Python show)
3. php          0.64   (programming language)
4. perl         0.63   (programming language)
5. monkey       0.62   (animal)
```

Interesting! "Python" has **three meanings** — a snake, a comedy group, and a programming language. The vector sits somewhere in the middle of all three.

### Most similar to "paris"
```
1. france       0.80
2. brussels     0.78
3. amsterdam    0.78
4. vienna       0.74
5. london       0.73
```

All European capitals. The model figured out geography on its own.

---

## Summary of Part 1

| Concept | One-Line Explanation |
|---|---|
| Word vector | A list of 50 numbers that represents a word |
| The 50 numbers | Hidden properties the computer discovered by reading text |
| How it learns | Words in similar sentences get similar numbers |
| Cosine similarity | A score from -1 to 1 that says how similar two words are |
| GloVe | A ready-made set of word vectors trained on 6 billion words |
| Key insight | The model learns usage, not meaning |

---

**Next:** [Part 2 — Vector Arithmetic, Analogies, and Bias](part2_vector_arithmetic_and_bias.md)
