from __future__ import annotations
from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from utils.retrievers import BM25Retriever, DenseRetriever


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    weights: list[float] | None = None,
    k: int = 20,
) -> list[tuple[str, float]]:

    if weights is None:
        weights = [1.0] * len(rankings)

    if len(rankings) != len(weights) or k < 0:
        raise ValueError("Invalid fusion configuration")
    scores: dict[str, float] = defaultdict(float)

    for ranking, weight in zip(rankings, weights):
        for rank, doc_id in enumerate(dict.fromkeys(ranking), start=1):
            scores[doc_id] += weight / (k + rank)

    return sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True,
    )


def hybrid_candidates(
    query: str,
    bm25: BM25Retriever,
    dense: DenseRetriever,
    candidate_k: int = 50,
) -> list[tuple[str, float]]:

    bm25_ids = [doc_id for doc_id, _ in bm25.search(query, k=candidate_k)]

    dense_ids = [doc_id for doc_id, _ in dense.search(query, k=candidate_k)]

    return reciprocal_rank_fusion(
        [bm25_ids, dense_ids],
        weights=[0.3, 0.7],
    )[:candidate_k]
