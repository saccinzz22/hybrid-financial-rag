from pathlib import Path
import bm25s
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "fiqa"
BM25_INDEX_DIR = BASE_DIR / "indexes" / "bm25"
DENSE_INDEX_DIR = BASE_DIR / "indexes" / "dense"

MODEL_NAME = "BAAI/bge-base-en-v1.5"


def load_corpus() -> pd.DataFrame:
    return pd.read_parquet(DATA_DIR / "corpus.parquet")


class BM25Retriever:
    def __init__(self):
        self.retriever = bm25s.BM25.load(str(BM25_INDEX_DIR))
        self.doc_ids = (BM25_INDEX_DIR / "doc_ids.txt").read_text().splitlines()

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        query_tokens = bm25s.tokenize([query], stopwords="en")
        indices, scores = self.retriever.retrieve(query_tokens, k=k)
        return [
            (self.doc_ids[i], float(scores[0][j]))
            for j, i in enumerate(indices[0].tolist())
        ]


class DenseRetriever:
    def __init__(self):
        embeddings_path = DENSE_INDEX_DIR / "embeddings.npy"
        if not embeddings_path.exists():
            raise FileNotFoundError(
                f"Embeddings not found at {embeddings_path}. Run build_dense.py first."
            )
        self.doc_embeddings = np.load(embeddings_path)
        self.doc_ids = (DENSE_INDEX_DIR / "doc_ids.txt").read_text().splitlines()
        self.model = SentenceTransformer(MODEL_NAME)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        query_instruction = "Represent this sentence for searching relevant passages: "
        query_embedding = self.model.encode(
            query_instruction + query, convert_to_numpy=True, normalize_embeddings=True
        )
        scores = self.doc_embeddings @ query_embedding
        top_k = np.argsort(-scores)[:k]
        return [(self.doc_ids[i], float(scores[i])) for i in top_k]
