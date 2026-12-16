"""
Semantic Document Search Engine
A self-contained teaching demo using concept-based dense vectors.
For production, replace the demo encoder with OpenAI/Gemini embeddings
(see README pseudocode). No API key or external package is required.
"""
import argparse
import csv
import math
import re
from pathlib import Path

DATA_FILE = Path(__file__).with_name("workshops.csv")

# Small, transparent concept vocabulary for this fictional workshop domain.
# Related words share a dimension; this is a teaching approximation,
# not a trained language model.
CONCEPTS = {
    "python": ["python", "programming", "coding", "code"],
    "data": ["data", "dataset", "datasets", "analysis", "analytics", "pandas"],
    "web": ["web", "website", "websites", "html", "css", "page", "pages", "responsive"],
    "machine_learning": ["machine learning", "ml", "artificial intelligence", "ai", "model", "models", "prediction", "predictions", "pattern", "patterns", "classification", "regression", "training"],
    "communication": ["public speaking", "speaking", "presentation", "presentations", "speech", "audience", "confidence", "stage fear"],
    "security": ["cybersecurity", "security", "online safety", "password", "phishing", "threat", "protection", "secure"],
    "database": ["database", "databases", "sql", "query", "queries", "relational", "tables", "joins"],
    "cloud": ["cloud", "virtual machine", "storage", "deployment", "infrastructure", "scalable", "services"],
    "design": ["design", "ui", "ux", "wireframe", "wireframes", "prototype", "prototypes", "usability", "user research"],
    "learning": ["learn", "learning", "understand", "introduction", "fundamentals", "basics", "essentials", "workshop"],
}

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def demo_embedding(text):
    """Return a normalized concept vector; similar meanings share dimensions."""
    lower = text.lower()
    tokens = set(tokenize(lower))
    vector = []
    for words in CONCEPTS.values():
        score = 0.0
        for phrase in words:
            if " " in phrase and phrase in lower:
                score += 1.0
            elif " " not in phrase and phrase in tokens:
                score += 1.0
        vector.append(score)
    norm = math.sqrt(sum(x*x for x in vector))
    return [x/norm for x in vector] if norm else vector

def cosine(a, b):
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(x*x for x in b))
    if not na or not nb:
        return 0.0
    return sum(x*y for x, y in zip(a, b)) / (na * nb)

def lexical_score(query, document):
    """Simple token overlap baseline (Jaccard similarity)."""
    q, d = set(tokenize(query)), set(tokenize(document))
    return len(q & d) / len(q | d) if q | d else 0.0

def load_workshops():
    with DATA_FILE.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def searchable_text(row):
    return " ".join([row["title"], row["category"], row["description"]])

def search(query, rows=None, top_k=3):
    rows = rows if rows is not None else load_workshops()
    qv = demo_embedding(query)
    results = []
    for row in rows:
        score = cosine(qv, demo_embedding(searchable_text(row)))
        results.append((score, row))
    return sorted(results, key=lambda x: x[0], reverse=True)[:top_k]

def print_results(query, results):
    print(f"\nQuery: {query}")
    for score, row in results:
        print(f"{score:.3f} | {row['title']} | {row['category']} | {row['date']}")

def run_demo():
    rows = load_workshops()
    print("SEMANTIC DOCUMENT SEARCH ENGINE")
    print(f"Indexed fictional workshops: {len(rows)}")
    examples = [
        "How can I become better at giving talks to an audience?",
        "I want to create a mobile-friendly website.",
        "Teach me how computers learn patterns and make predictions.",
        "What are some delicious dinner recipes?"
    ]
    for q in examples:
        results = search(q, rows, top_k=1)
        score, row = results[0]
        display = score >= 0.20
        print(f"\nQuery: {q}")
        print(f"Top result: {row['title']} ({score:.3f})")
        print(f"Display result: {'YES' if display else 'NO'}")
    print("\nInteractive search: enter a query, or type 'exit'.")
    while True:
        try:
            query = input("Search> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not query:
            print("Please enter a search phrase.")
            continue
        results = search(query, rows)
        if results and results[0][0] >= 0.20:
            print_results(query, results)
        else:
            print("No sufficiently relevant workshop found.")

def main():
    parser = argparse.ArgumentParser(description="Search eight fictional workshop descriptions.")
    parser.add_argument("--query", help="Search phrase (omit to run demo and interactive mode).")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    if args.query:
        results = search(args.query, top_k=max(1, args.top_k))
        if results and results[0][0] >= 0.20:
            print_results(args.query, results)
        else:
            print("No sufficiently relevant workshop found.")
    else:
        run_demo()

if __name__ == "__main__":
    main()
