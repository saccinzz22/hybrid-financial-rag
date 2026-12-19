"""
The RRF stage combines BM25 and dense rankings.
The reranker then jointly evaluates the query and each candidate
document and produces a relevance score.

Model:
    BAAI/bge-reranker-v2-m3

This model runs locally and does not require an API key.
"""

from FlagEmbedding import FlagReranker
from utils.fusion import hybrid_candidates
from utils.retrievers import BM25Retriever, DenseRetriever, load_corpus

# Configuration
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
CANDIDATE_K = 50

# Load retrievers and corpus
bm25 = BM25Retriever()
dense = DenseRetriever()
corpus = load_corpus()

# Make sure document IDs are strings
corpus["_id"] = corpus["_id"].astype(str)

# Faster document lookup
corpus_by_id = corpus.set_index("_id")

# Load reranker
print(f"Loading reranker: {RERANK_MODEL}")
reranker = FlagReranker(RERANK_MODEL, use_fp16=True)
print("Reranker loaded successfully")


# Reranking function
def search_reranked(
    query: str, k: int = 10, candidate_k: int = CANDIDATE_K
) -> list[tuple[str, float]]:
    """
    Retrieve candidates using BM25 + dense + RRF,
    then rerank the candidates using BGE reranker.

    Returns:
        List of (doc_id, reranker_score) pairs.
    """
    candidates = hybrid_candidates(query, bm25, dense, candidate_k=candidate_k)
    candidate_ids = [doc_id for doc_id, _ in candidates]
    candidate_texts = [
        str(corpus_by_id.loc[doc_id, "text"]) for doc_id in candidate_ids
    ]
    # Create query-document pairs
    pairs = [(query, document) for document in candidate_texts]
    # Rerank candidates
    scores = reranker.compute_score(pairs, normalize=True)
    # compute_score() may return a scalar when only one
    # pair is provided, so normalize it to a list.
    if not isinstance(scores, list):
        scores = [scores]
    # Combine IDs and reranker scores
    reranked = list(zip(candidate_ids, scores))
    # Sort by reranker score
    reranked.sort(key=lambda x: x[1], reverse=True)
    # Return top-k
    return [(doc_id, float(score)) for doc_id, score in reranked[:k]]


# Display results
def show(label: str, results: list[tuple[str, float]]) -> None:
    print(f"\n{label}")
    for rank, (doc_id, score) in enumerate(results[:5], start=1):
        text = str(corpus_by_id.loc[doc_id, "text"])
        print(f"  {rank}. [{score:.4f}] {doc_id}  {text[:100]}")


if __name__ == "__main__":
    query = "Where should I park my rainy-day fund?"
    print(f"\nQuery: {query}")
    # Hybrid RRF results
    hybrid_results = hybrid_candidates(query, bm25, dense, candidate_k=CANDIDATE_K)
    # Reranked results
    reranked_results = search_reranked(query, k=5, candidate_k=CANDIDATE_K)
    show("Hybrid (RRF) - Top 5", hybrid_results[:5])
    show("Hybrid + BGE Reranker - Top 5", reranked_results)
