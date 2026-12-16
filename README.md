# Semantic Document Search Engine

A small, independent Python search engine for **eight fictional workshop descriptions**. It searches titles, categories, and descriptions and returns ranked matches.

## 1. Project files

- `main.py` — indexing, vector creation, cosine similarity, ranking, and command-line search.
- `workshops.csv` — eight fictional records with ID, title, category, date, and description.
- `evaluation.csv` — test cases and results filled by actually running the program.
- `outputs.txt` — captured output from the executed demo.
- `requirements.txt` — no third-party packages are required.

## 2. Run the project

Install Python 3.8 or later. Open Command Prompt / Terminal in this folder and run:

```bash
python main.py
```

Search for one topic:

```bash
python main.py --query "I want to build a website that works on phones"
```

Exit the interactive search by typing `exit`.

## 3. How the search works

The included offline encoder maps words and phrases into a small dense concept vector. For example, “giving talks to an audience” and “public speaking” activate the same communication concept. The engine compares normalized vectors with cosine similarity and ranks the records.

**Important limitation:** this is a transparent, domain-specific teaching encoder, not a pretrained neural embedding model. It demonstrates vector indexing and semantic-style matching without requiring an API key or internet connection. It will not understand arbitrary language as well as a trained embedding model. For a real application, replace `demo_embedding()` with an OpenAI or Gemini embedding API and store the model name with every index.

### Lexical match versus semantic match

Example paraphrases:
- Indexed text: “Practice confident presentations, clear speech, audience engagement, and overcoming stage fear.”
- Query: “How can I become better at giving talks to an audience?”

A strict exact-word lexical matcher may find few or no shared terms. A semantic embedding model should match the query to **Effective Public Speaking** because both express the same idea. The included demo encoder handles this particular example through its small phrase/concept vocabulary. Lexical methods can fail when synonyms, paraphrases, different word forms, or different sentence structures express the same meaning.

## 4. Two-dimensional vector sketch

Use three illustrative vectors:
- A = (1, 0)
- B = (1, 1)
- C = (0, 1)

A simple sketch:

```text
 y
 1       C(0,1)       B(1,1)
 |          •-----------•
 |
 0       •--------------------> x
         A(1,0)
```

For query vector A, cosine similarity is 1.000 with A, 0.707 with B, and 0.000 with C. Euclidean distances are 0, 1, and √2 respectively. Thus A is closest under both measures. In general, cosine compares direction while Euclidean distance compares straight-line separation; the rankings can differ when vector magnitudes vary.

## 5. Required cosine calculation

For vectors X = (1,0) and Y = (1,1):

`cos(X,Y) = (1×1 + 0×1) / (sqrt(1) × sqrt(2)) = 1/sqrt(2) = 0.7071`

For X = (1,0) and Z = (0,1):

`cos(X,Z) = (1×0 + 0×1) / (1 × 1) = 0`

Therefore, (1,1) is more similar in direction to (1,0) than (0,1) is.

## 6. Semantic query test cases

The executed demo uses three relevant queries and one unrelated query:
1. “How can I become better at giving talks to an audience?” → Effective Public Speaking.
2. “I want to create a mobile-friendly website.” → Building Websites with HTML and CSS.
3. “Teach me how computers learn patterns and make predictions.” → Introduction to Machine Learning.
4. “What are some delicious dinner recipes?” → unrelated; should not display a workshop.

A result is displayed only when its top cosine score is at least `0.20`. This is a simple demo threshold; production thresholds should be calibrated on representative queries.

## 7. OpenAI and Gemini embedding pseudocode

```text
INDEXING:
  choose provider = "OpenAI" or "Gemini"
  choose model_name explicitly
  for each workshop:
      text = title + category + description
      vector = provider.embed(text, model=model_name)
      vector_database.upsert(
          id=workshop.id,
          vector=vector,
          metadata={
              title: workshop.title,
              category: workshop.category,
              date: workshop.date,
              description: workshop.description,
              embedding_provider: provider,
              embedding_model: model_name
          }
      )

QUERY:
  query_vector = provider.embed(user_query, model=model_name)
  results = vector_database.search(query_vector, top_k=5)
  display results above a calibrated similarity threshold
```

Always use the same compatible embedding model for indexing and querying. If the model changes, rebuild/re-embed the index or maintain separate indexes; record provider and model in metadata so incompatible vectors are not mixed.

## 8. Vector database record design

| Field | Storage | Reason |
|---|---|---|
| `id` | Metadata / primary key | Unique record identity |
| `title` | Metadata and optionally embedded text | Display and filtering; also contributes meaning |
| `category` | Metadata and embedded text | Filter by category and include context in vector |
| `date` | Metadata | Date filtering/sorting; usually not semantic content |
| `description` | Embedded vector content and optionally metadata | Main text used to understand meaning |
| `embedding_provider` | Metadata | Identifies embedding service |
| `embedding_model` | Metadata | Prevents mixing incompatible vector spaces |

## 9. Key observations

1. Exact-word matching can miss a useful result when the query is phrased differently from the document.
2. Cosine similarity measures vector direction and is useful for comparing normalized text embeddings.
3. Metadata such as category and date supports filtering, while titles and descriptions provide the text used to create searchable vectors.

## 10. Evaluation

Open `evaluation.csv` to see the results recorded by executing the local program. The table records expected and actual top results, score, display decision, and pass/fail. Re-run `python main.py` if you change the test data or code, and update the evaluation results from the new execution.
