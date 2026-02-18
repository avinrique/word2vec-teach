"""
Word Vector Exploration
=======================
Pre-trained GloVe word vectors: semantic arithmetic, analogies, clustering.
"""

import os
import sys
import zipfile
import urllib.request
import numpy as np
from collections import defaultdict

# ── Download & load GloVe ────────────────────────────────────────────────────

GLOVE_URL  = "https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip"
GLOVE_FILE = "glove.6B.50d.txt"
DATA_DIR   = os.path.join(os.path.dirname(__file__), "data")
LOCAL_PATH = os.path.join(DATA_DIR, GLOVE_FILE)


def _progress(block, block_size, total):
    done = block * block_size
    if total > 0:
        pct = min(done / total * 100, 100)
        bar = "#" * int(pct // 2)
        print(f"\r  [{bar:<50}] {pct:5.1f}%", end="", flush=True)


def download_glove():
    os.makedirs(DATA_DIR, exist_ok=True)
    zip_path = os.path.join(DATA_DIR, "glove.6B.zip")

    if not os.path.exists(LOCAL_PATH):
        if not os.path.exists(zip_path):
            print(f"Downloading GloVe 6B (862 MB) …")
            urllib.request.urlretrieve(GLOVE_URL, zip_path, reporthook=_progress)
            print()
        print("Extracting 50-d vectors …")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extract(GLOVE_FILE, DATA_DIR)
        print("Done.\n")


def load_glove(path=LOCAL_PATH, max_words=None):
    """Return (words list, word→idx dict, embedding matrix [V×D])."""
    words, vectors = [], []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_words and i >= max_words:
                break
            parts = line.rstrip().split(" ")
            words.append(parts[0])
            vectors.append(np.array(parts[1:], dtype=np.float32))
    matrix = np.vstack(vectors)                        # [V, D]
    word2idx = {w: i for i, w in enumerate(words)}
    return words, word2idx, matrix


# ── Core vector operations ────────────────────────────────────────────────────

def normalize(matrix):
    """L2-normalize each row in-place; return the matrix."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return matrix / norms


def cosine_sim(a, b):
    """Cosine similarity between two 1-D vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def vec(word, word2idx, emb):
    """Look up the embedding for a word."""
    if word not in word2idx:
        raise KeyError(f"'{word}' not in vocabulary")
    return emb[word2idx[word]]


def most_similar(query_vec, words, emb_norm, word2idx, topn=10, exclude=()):
    """Return topn (word, score) pairs most similar to query_vec."""
    q = query_vec / (np.linalg.norm(query_vec) + 1e-9)
    scores = emb_norm @ q                              # [V]
    exclude_idx = {word2idx[w] for w in exclude if w in word2idx}
    best = []
    for idx in np.argsort(scores)[::-1]:
        if idx not in exclude_idx:
            best.append((words[idx], float(scores[idx])))
        if len(best) >= topn:
            break
    return best


def analogy(pos, neg, words, emb, emb_norm, word2idx, topn=5):
    """
    Solve: pos[0] - neg[0] + pos[1] = ?
    E.g.  king   - man    + woman   = queen
    """
    result = np.zeros(emb.shape[1], dtype=np.float32)
    for w in pos:
        result += vec(w, word2idx, emb)
    for w in neg:
        result -= vec(w, word2idx, emb)
    exclude = pos + neg
    return most_similar(result, words, emb_norm, word2idx, topn=topn, exclude=exclude)


# ── Pretty printers ───────────────────────────────────────────────────────────

def print_similar(title, results):
    print(f"\n{'─'*55}")
    print(f"  {title}")
    print(f"{'─'*55}")
    for rank, (word, score) in enumerate(results, 1):
        bar = "█" * int(score * 30)
        print(f"  {rank:2d}. {word:<20s}  {score:.4f}  {bar}")


def print_analogy(question, results):
    print(f"\n{'─'*55}")
    print(f"  {question}")
    print(f"{'─'*55}")
    print(f"  {'Rank':<6}{'Word':<22}{'Score'}")
    print(f"  {'----':<6}{'----':<22}{'-----'}")
    for rank, (word, score) in enumerate(results, 1):
        print(f"  {rank:<6}{word:<22}{score:.4f}")


# ── Visualization ─────────────────────────────────────────────────────────────

def tsne_plot(word_groups, words, word2idx, emb, title="Word Vector Clusters"):
    """t-SNE 2-D projection of selected word groups."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.manifold import TSNE
    except ImportError:
        print("matplotlib/sklearn not available – skipping plot.")
        return

    all_words, colors, labels = [], [], []
    palette = ["#e63946", "#457b9d", "#2a9d8f", "#e9c46a",
               "#f4a261", "#264653", "#a8dadc", "#6a4c93"]

    for i, (group_label, word_list) in enumerate(word_groups.items()):
        valid = [w for w in word_list if w in word2idx]
        all_words.extend(valid)
        colors.extend([palette[i % len(palette)]] * len(valid))
        labels.extend([group_label] * len(valid))

    if len(all_words) < 5:
        print("Not enough words for t-SNE plot.")
        return

    matrix = np.vstack([emb[word2idx[w]] for w in all_words])
    n = len(all_words)
    perplexity = min(30, n - 1)
    coords = TSNE(n_components=2, perplexity=perplexity,
                  random_state=42, max_iter=1000).fit_transform(matrix)

    fig, ax = plt.subplots(figsize=(12, 9))
    seen = set()
    for (x, y), word, color, label in zip(coords, all_words, colors, labels):
        legend_label = label if label not in seen else None
        ax.scatter(x, y, color=color, s=80, alpha=0.85, label=legend_label)
        ax.annotate(word, (x, y), fontsize=8.5, ha="center",
                    va="bottom", xytext=(0, 4), textcoords="offset points")
        seen.add(label)

    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("t-SNE dimension 1")
    ax.set_ylabel("t-SNE dimension 2")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "tsne_clusters.png")
    plt.savefig(out, dpi=150)
    print(f"\n  [Saved t-SNE plot → {out}]")
    plt.close()


def arithmetic_plot(experiments, words, word2idx, emb):
    """Visualize vector arithmetic in 2-D PCA space."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.decomposition import PCA
    except ImportError:
        return

    involved = set()
    for exp in experiments:
        involved.update(exp["pos"] + exp["neg"] + [exp["result"]])
    involved = [w for w in involved if w in word2idx]

    matrix = np.vstack([emb[word2idx[w]] for w in involved])
    pca = PCA(n_components=2, random_state=42)
    coords_2d = pca.fit_transform(matrix)
    word_coords = {w: coords_2d[i] for i, w in enumerate(involved)}

    fig, axes = plt.subplots(1, len(experiments), figsize=(7 * len(experiments), 6))
    if len(experiments) == 1:
        axes = [axes]

    for ax, exp in zip(axes, experiments):
        colors_map = {}
        for w in exp["pos"]:
            colors_map[w] = "#2a9d8f"
        for w in exp["neg"]:
            colors_map[w] = "#e63946"
        colors_map[exp["result"]] = "#e9c46a"

        for w, color in colors_map.items():
            if w not in word_coords:
                continue
            x, y = word_coords[w]
            ax.scatter(x, y, color=color, s=150, zorder=5)
            ax.annotate(w, (x, y), fontsize=11, fontweight="bold",
                        ha="center", va="bottom",
                        xytext=(0, 7), textcoords="offset points")

        # draw arithmetic arrow
        pos_vecs = [word_coords[w] for w in exp["pos"] if w in word_coords]
        neg_vecs = [word_coords[w] for w in exp["neg"] if w in word_coords]
        if pos_vecs and neg_vecs:
            start = np.mean(pos_vecs, axis=0)
            end   = np.mean(neg_vecs, axis=0)
            ax.annotate("", xy=end, xytext=start,
                        arrowprops=dict(arrowstyle="-|>", color="#e63946",
                                        lw=1.5, linestyle="dashed"))

        ax.set_title(exp["title"], fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.2)
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")

    # legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#2a9d8f", label="Positive terms"),
        Patch(facecolor="#e63946", label="Negative terms"),
        Patch(facecolor="#e9c46a", label="Result"),
    ]
    fig.legend(handles=legend_elements, loc="lower center",
               ncol=3, framealpha=0.9)
    plt.tight_layout(rect=[0, 0.07, 1, 1])
    out = os.path.join(os.path.dirname(__file__), "vector_arithmetic.png")
    plt.savefig(out, dpi=150)
    print(f"  [Saved arithmetic plot → {out}]")
    plt.close()


# ── Main exploration ──────────────────────────────────────────────────────────

def run():
    # ── 1. Load vectors ──────────────────────────────────────────────────────
    download_glove()
    print("Loading GloVe 6B 50d vectors …", end=" ", flush=True)
    words, word2idx, emb = load_glove()
    emb_norm = normalize(emb.copy())
    print(f"done.  Vocabulary: {len(words):,}  Dims: {emb.shape[1]}")

    # ── 2. Basic similarity ──────────────────────────────────────────────────
    print("\n" + "═" * 55)
    print("  SECTION 1 · NEAREST NEIGHBORS")
    print("═" * 55)

    queries = ["king", "python", "music", "paris", "doctor"]
    for q in queries:
        results = most_similar(vec(q, word2idx, emb), words, emb_norm,
                               word2idx, topn=8, exclude=[q])
        print_similar(f"Most similar to '{q}'", results)

    # ── 3. Pairwise similarities ─────────────────────────────────────────────
    print("\n\n" + "═" * 55)
    print("  SECTION 2 · PAIRWISE COSINE SIMILARITIES")
    print("═" * 55)

    pairs = [
        ("cat",     "dog"),
        ("cat",     "car"),
        ("france",  "paris"),
        ("france",  "berlin"),
        ("king",    "queen"),
        ("man",     "woman"),
        ("happy",   "sad"),
        ("happy",   "table"),
        ("run",     "jog"),
        ("run",     "ocean"),
    ]
    print(f"\n  {'Word 1':<14} {'Word 2':<14} {'Similarity':>10}  {'Relation'}")
    print(f"  {'------':<14} {'------':<14} {'----------':>10}  {'--------'}")
    for w1, w2 in pairs:
        try:
            sim = cosine_sim(vec(w1, word2idx, emb), vec(w2, word2idx, emb))
            bar = "█" * int(sim * 25)
            rel = ("similar" if sim > 0.6 else
                   "related" if sim > 0.3 else "unrelated")
            print(f"  {w1:<14} {w2:<14} {sim:>10.4f}  {bar:<25} {rel}")
        except KeyError as e:
            print(f"  {e}")

    # ── 4. Vector arithmetic / analogies ────────────────────────────────────
    print("\n\n" + "═" * 55)
    print("  SECTION 3 · VECTOR ARITHMETIC  (a − b + c = ?)")
    print("═" * 55)

    analogies = [
        # (positive_words,       negative_words,         question)
        (["king",   "woman"],   ["man"],                 "king − man + woman"),
        (["paris",  "germany"], ["france"],              "paris − france + germany"),
        (["slow",   "fastest"], ["fast"],                "slow − fast + fastest"),
        (["doctor", "woman"],   ["man"],                 "doctor − man + woman"),
        (["walked", "eat"],     ["walk"],                "walked − walk + eat"),
        (["big",    "cold"],    ["hot"],                 "big − hot + cold"),
        (["tokyo",  "china"],   ["japan"],               "tokyo − japan + china"),
        (["son",    "girl"],    ["boy"],                 "son − boy + girl"),
    ]

    arithmetic_experiments = []
    for pos, neg, question in analogies:
        results = analogy(pos, neg, words, emb, emb_norm, word2idx, topn=5)
        label = f"{question} = ?"
        print_analogy(label, results)
        arithmetic_experiments.append({
            "title":  label,
            "pos":    pos,
            "neg":    neg,
            "result": results[0][0] if results else "",
        })

    # ── 5. Semantic directions ───────────────────────────────────────────────
    print("\n\n" + "═" * 55)
    print("  SECTION 4 · SEMANTIC DIRECTIONS")
    print("═" * 55)

    directions = {
        "gender (man→woman)":  ("woman", "man"),
        "royalty":             ("king",  "queen"),
        "tense (past→pres)":   ("eat",   "ate"),
        "scale (big→small)":   ("small", "big"),
        "capital":             ("paris", "france"),
    }

    probe_words = ["actor", "nurse", "scientist", "chef", "engineer",
                   "artist", "teacher", "pilot", "writer", "athlete"]

    for dir_name, (pos_w, neg_w) in directions.items():
        direction = vec(pos_w, word2idx, emb) - vec(neg_w, word2idx, emb)
        scores = []
        for w in probe_words:
            if w in word2idx:
                v = vec(w, word2idx, emb)
                score = float(np.dot(v, direction) /
                              (np.linalg.norm(v) * np.linalg.norm(direction) + 1e-9))
                scores.append((w, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        print(f"\n  Direction: {dir_name}  [{pos_w} − {neg_w}]")
        print(f"  {'Word':<16} Score")
        print(f"  {'----':<16} -----")
        for w, s in scores:
            bar = "▶" * max(0, int((s + 0.3) * 25))
            print(f"  {w:<16} {s:+.4f}  {bar}")

    # ── 6. Word clusters ─────────────────────────────────────────────────────
    print("\n\n" + "═" * 55)
    print("  SECTION 5 · t-SNE CLUSTER VISUALIZATION")
    print("═" * 55)

    word_groups = {
        "Countries":   ["france", "germany", "italy", "spain", "china",
                        "japan", "india", "brazil", "canada", "russia"],
        "Capitals":    ["paris", "berlin", "rome", "madrid", "beijing",
                        "tokyo", "delhi", "brasilia", "ottawa", "moscow"],
        "Animals":     ["cat", "dog", "horse", "lion", "tiger",
                        "elephant", "bear", "wolf", "fox", "eagle"],
        "Professions": ["doctor", "teacher", "engineer", "nurse", "pilot",
                        "chef", "lawyer", "scientist", "artist", "musician"],
        "Emotions":    ["happy", "sad", "angry", "fearful", "surprised",
                        "disgusted", "joyful", "anxious", "calm", "excited"],
    }
    print("\n  Generating t-SNE plot …", end=" ", flush=True)
    tsne_plot(word_groups, words, word2idx, emb,
              title="GloVe 6B 50d · Semantic Word Clusters (t-SNE)")
    print("done.")

    # ── 7. Arithmetic PCA plot ───────────────────────────────────────────────
    print("  Generating vector arithmetic PCA plot …", end=" ", flush=True)
    arithmetic_plot(arithmetic_experiments[:3], words, word2idx, emb)
    print("done.")

    # ── 8. Summary statistics ────────────────────────────────────────────────
    print("\n\n" + "═" * 55)
    print("  SECTION 6 · EMBEDDING STATISTICS")
    print("═" * 55)
    print(f"\n  Vocabulary size : {len(words):>10,}")
    print(f"  Dimensions      : {emb.shape[1]:>10}")
    print(f"  Matrix shape    : {str(emb.shape):>10}")
    print(f"  Mean L2 norm    : {np.mean(np.linalg.norm(emb, axis=1)):>10.4f}")
    print(f"  Std L2 norm     : {np.std(np.linalg.norm(emb, axis=1)):>10.4f}")
    print(f"  Global mean     : {emb.mean():>10.6f}")
    print(f"  Global std      : {emb.std():>10.6f}")
    print(f"  Min value       : {emb.min():>10.4f}")
    print(f"  Max value       : {emb.max():>10.4f}")

    top20_norms = sorted(
        [(words[i], float(np.linalg.norm(emb[i]))) for i in range(len(words))],
        key=lambda x: x[1], reverse=True)[:10]
    print(f"\n  Top 10 words by L2 norm:")
    for w, n in top20_norms:
        print(f"    {w:<20}  ‖v‖ = {n:.4f}")

    print("\n\n" + "═" * 55)
    print("  ALL DONE")
    print("═" * 55 + "\n")


if __name__ == "__main__":
    run()
