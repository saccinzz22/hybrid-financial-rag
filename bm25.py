from pathlib import Path
import bm25s
import pandas as pd

DATA_DIR = Path(__file__).parent / "data" / "fiqa"
INDEX_DIR = Path(__file__).parent / "indexes" / "bm25"

# Load corpus
corpus = pd.read_parquet(DATA_DIR / "corpus.parquet")

# Create doc_id -> document text mapping
doc_text_map = dict(zip(corpus["_id"], corpus["text"]))

# Load BM25 index
retriever = bm25s.BM25.load(str(INDEX_DIR))

# Load BM25 position -> FiQA doc_id mapping
doc_id = (INDEX_DIR / "doc_ids.txt").read_text().splitlines()


def search_bm25(query: str, k: int = 10) -> list[tuple[str, float]]:
    """Return the top-k (doc_id, score) pairs for a query."""
    query_tokens = bm25s.tokenize([query], stopwords="en")
    indices, scores = retriever.retrieve(query_tokens, k=k)
    # indices[0] is a numpy array of integer positions in doc_ids.
    return [(doc_id[i], float(scores[0][j])) for j, i in enumerate(indices[0].tolist())]


if __name__ == "__main__":
    query = "Where should I park my rainy-day fund?"
    print(f"\nQuery: {query}\n")
    for i, (doc_id, score) in enumerate(search_bm25(query, k=5), 1):
        text = corpus.loc[corpus["_id"] == doc_id, "text"].iloc[0]
        print(f"{i}. [{score:6.2f}] {doc_id}  {text[:80]}")
