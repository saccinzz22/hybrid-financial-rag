from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "fiqa"
INDEX_DIR = BASE_DIR / "indexes" / "dense"

MODEL_NAME = "BAAI/bge-base-en-v1.5"

# Load corpus
corpus = pd.read_parquet(DATA_DIR / "corpus.parquet")

# Convert IDs and text to regular Python strings
doc_ids: list[str] = corpus["_id"].astype(str).tolist()
doc_texts: list[str] = corpus["text"].fillna("").astype(str).tolist()
# Create document ID -> document text mapping
doc_text_map: dict[str, str] = dict(zip(doc_ids, doc_texts))
# Load document IDs from dense index
saved_doc_ids: list[str] = (INDEX_DIR / "doc_ids.txt").read_text().splitlines()
# Use the IDs saved alongside the embeddings
doc_ids = saved_doc_ids

# Load document embeddings
embeddings_path = INDEX_DIR / "embeddings.npy"
if not embeddings_path.exists():
    raise FileNotFoundError(
        f"Embeddings not found at {embeddings_path}. Run build_dense.py first."
    )
doc_embeddings = np.load(embeddings_path)
print(f"Loaded embeddings: {doc_embeddings.shape}")

# Load embedding model
print(f"Loading embedding model: {MODEL_NAME}")
model = SentenceTransformer(MODEL_NAME)
print("Model loaded successfully")


# Dense retrieval
def search_dense(query: str, k: int = 10) -> list[tuple[str, float]]:
    """
    Return the top-k (doc_id, cosine similarity) pairs.
    """
    # BGE recommends adding an instruction to the query
    query_instruction = "Represent this sentence for searching relevant passages: "
    # Generate query embedding
    query_embedding = model.encode(
        query_instruction + query, convert_to_numpy=True, normalize_embeddings=True
    )
    # Both document and query embeddings are normalized.
    # Therefore, dot product = cosine similarity.
    scores = doc_embeddings @ query_embedding
    # Get indices of top-k highest scoring documents
    top_k = np.argsort(-scores)[:k]
    # Convert embedding positions -> document IDs
    results = [(doc_ids[i], float(scores[i])) for i in top_k]
    return results


if __name__ == "__main__":
    query = "Where should I park my rainy-day fund?"
    results = search_dense(query, k=5)
    print(f"\nQuery: {query}\n")
    print("Dense Retrieval Results:")
    for rank, (doc_id, score) in enumerate(results, start=1):
        # Retrieve document text
        text = doc_text_map[str(doc_id)]
        print(f"\n{rank}. [{score:.4f}] {doc_id}")
        print(f"   {text[:300]}...")
