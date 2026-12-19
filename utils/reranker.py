import numpy as np
import pandas as pd
from FlagEmbedding import FlagReranker
from utils.fusion import hybrid_candidates
from utils.retrievers import BM25Retriever, DenseRetriever

# Configuration
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

# Load reranker
print(f"Loading reranker: {RERANK_MODEL}")
reranker = FlagReranker(RERANK_MODEL, use_fp16=True)
print("Reranker loaded successfully")


# Rerank candidate documents
def rerank_with_bge(
    query: str, candidate_ids: list[str], corpus_by_id: pd.DataFrame, k: int = 10
) -> list[tuple[str, float]]:
    # Get document texts
    candidate_texts = [
        str(corpus_by_id.loc[doc_id, "text"]) for doc_id in candidate_ids
    ]
    # Create query-document pairs
    pairs: list[tuple[str, str]] = [(query, document) for document in candidate_texts]
    # Compute reranker scores
    scores = reranker.compute_score(pairs, normalize=True)
    # Convert output to a 1-D NumPy array.
    # This handles both scalar and array-like outputs.
    score_array = np.asarray(scores).reshape(-1)
    # Combine document IDs with scores
    reranked: list[tuple[str, float]] = [
        (doc_id, float(score)) for doc_id, score in zip(candidate_ids, score_array)
    ]
    # Sort by relevance score
    reranked.sort(key=lambda x: x[1], reverse=True)
    return reranked[:k]


# Complete hybrid + reranking search
def search_reranked(
    query: str,
    bm25: BM25Retriever,
    dense: DenseRetriever,
    corpus_by_id: pd.DataFrame,
    k: int = 10,
    candidate_k: int = 50,
) -> list[tuple[str, float]]:
    # Hybrid retrieval + RRF
    candidates = hybrid_candidates(query, bm25, dense, candidate_k=candidate_k)
    # Extract candidate document IDs
    candidate_ids = [doc_id for doc_id, _ in candidates]
    # Rerank candidates
    return rerank_with_bge(
        query=query, candidate_ids=candidate_ids, corpus_by_id=corpus_by_id, k=k
    )
