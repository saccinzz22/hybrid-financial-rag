"""
Reciprocal Rank Fusion (RRF).
Combine BM25 and dense retrieval into one ranked list.
RRF fuses rankings rather than raw retrieval scores:
    RRF_score(d) = sum(1 / (k + rank_r(d)))
where k is the smoothing constant.
"""

from collections import defaultdict
from utils.retrievers import BM25Retriever, DenseRetriever, load_corpus

K_RRF = 60


# RRF fusion function
def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = K_RRF
) -> list[tuple[str, float]]:
    """
    Fuse multiple ranked lists of document IDs.
    Parameters
    ----------
    rankings:
        A list containing ranked document-ID lists.
        Example:
            [
                ["doc1", "doc2", "doc3"],
                ["doc2", "doc4", "doc1"]
            ]
    k:
        RRF smoothing constant.
    Returns
    -------
    List of (doc_id, RRF score), sorted by descending score.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# Load retrievers
bm25 = BM25Retriever()
dense = DenseRetriever()
corpus = load_corpus()

# Faster document lookup for displaying results
doc_text_map: dict[str, str] = dict(
    zip(corpus["_id"].astype(str), corpus["text"].fillna("").astype(str))
)


# Hybrid search
def search_hybrid(
    query: str, k: int = 10, candidate_k: int = 50
) -> list[tuple[str, float]]:
    """
    Retrieve candidates using BM25 and dense retrieval,
    fuse their rankings using RRF, and return top-k.
    """
    bm25_results = bm25.search(query, k=candidate_k)
    dense_results = dense.search(query, k=candidate_k)
    # Extract only document IDs.
    # RRF works with ranks, not raw scores.
    bm25_ids = [doc_id for doc_id, _ in bm25_results]
    dense_ids = [doc_id for doc_id, _ in dense_results]
    # Fuse the two rankings
    fused_results = reciprocal_rank_fusion([bm25_ids, dense_ids])
    return fused_results[:k]


# Display results
def show(label: str, results: list[tuple[str, float]]) -> None:
    print(f"\n{label}")
    for rank, (doc_id, score) in enumerate(results[:5], start=1):
        text = doc_text_map[str(doc_id)]
        print(f"  {rank}. [{score:.4f}] {doc_id}  {text[:100]}")


if __name__ == "__main__":
    query = "Where should I park my rainy-day fund?"
    print(f"Query: {query}")
    show("BM25 only", bm25.search(query, k=5))
    show("Dense only", dense.search(query, k=5))
    show("Hybrid (RRF)", search_hybrid(query, k=5, candidate_k=50))
