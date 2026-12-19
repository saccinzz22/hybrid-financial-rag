"""
Evaluate the retrieval pipeline on the FiQA test set.

Methods evaluated:

    1. BM25
    2. Dense retrieval
    3. Hybrid retrieval using RRF
    4. Hybrid retrieval + BGE reranking

Metrics:

    - NDCG@10
    - Recall@10
    - Recall@50
    - Recall@100
    - Recall@200

Recall@K is measured on the retrieval stage before reranking.
This helps determine whether the retrieval pipeline is successfully
bringing relevant documents into the candidate pool.

The reranker is:
    BAAI/bge-reranker-v2-m3
"""

import math
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

from utils.retrievers import (
    DATA_DIR,
    BM25Retriever,
    DenseRetriever,
    load_corpus,
)
from utils.fusion import hybrid_candidates
from utils.reranker import rerank_with_bge


# --------------------------------------------------------------
# Configuration
# --------------------------------------------------------------

RERANK_SAMPLE_SIZE = 50
SEED = 42

CANDIDATE_K = 100
TOP_K = 10

# K values at which Recall will be measured
RECALL_KS = [10, 50, 100, 200]

# We need at least 200 documents from the retrieval systems
RETRIEVAL_K = max(RECALL_KS)


# --------------------------------------------------------------
# NDCG@K
# --------------------------------------------------------------


def ndcg_at_k(
    predicted_ids: list[str],
    relevant: dict[str, int],
    k: int = 10,
) -> float:
    """
    Calculate NDCG@k for a single query.

    predicted_ids:
        Ranked list of retrieved document IDs.

    relevant:
        Mapping of document ID -> relevance grade from qrels.

    k:
        Number of top-ranked documents to evaluate.
    """

    # DCG
    dcg = sum(
        relevant.get(doc_id, 0) / math.log2(rank + 2)
        for rank, doc_id in enumerate(predicted_ids[:k])
    )

    # Ideal DCG
    ideal_rels = sorted(
        relevant.values(),
        reverse=True,
    )[:k]

    idcg = sum(rel / math.log2(rank + 2) for rank, rel in enumerate(ideal_rels))

    # NDCG
    return dcg / idcg if idcg > 0 else 0.0


# --------------------------------------------------------------
# Recall@K
# --------------------------------------------------------------


def recall_at_k(
    predicted_ids: list[str],
    relevant: dict[str, int],
    k: int,
) -> float:
    """
    Calculate Recall@k for a single query.

    A document is considered relevant if its qrels score > 0.
    """

    # Ground-truth relevant documents
    relevant_ids = {doc_id for doc_id, score in relevant.items() if score > 0}

    if not relevant_ids:
        return 0.0

    # Retrieved documents in the top-k
    retrieved_ids = set(predicted_ids[:k])

    # Number of relevant documents successfully retrieved
    retrieved_relevant = len(retrieved_ids & relevant_ids)

    return retrieved_relevant / len(relevant_ids)


# --------------------------------------------------------------
# Load queries and qrels
# --------------------------------------------------------------

queries = pd.read_parquet(DATA_DIR / "queries.parquet")

qrels_df = pd.read_parquet(DATA_DIR / "qrels.parquet")


# --------------------------------------------------------------
# Build qrels dictionary
# --------------------------------------------------------------

qrels: dict[str, dict[str, int]] = defaultdict(dict)

for _, row in qrels_df.iterrows():
    query_id = str(row["query-id"])
    corpus_id = str(row["corpus-id"])
    relevance = int(row["score"])

    qrels[query_id][corpus_id] = relevance


# --------------------------------------------------------------
# Keep only queries that have relevance judgments
# --------------------------------------------------------------

queries["_id"] = queries["_id"].astype(str)

queries_with_qrels = queries[queries["_id"].isin(qrels.keys())].copy()


# --------------------------------------------------------------
# Sample queries
# --------------------------------------------------------------

if RERANK_SAMPLE_SIZE is None:
    sample = queries_with_qrels

else:
    sample = queries_with_qrels.sample(
        n=min(
            RERANK_SAMPLE_SIZE,
            len(queries_with_qrels),
        ),
        random_state=SEED,
    )


print(f"Evaluating on {len(sample)} queries (available: {len(queries_with_qrels)})")


# --------------------------------------------------------------
# Load retrieval components
# --------------------------------------------------------------

bm25 = BM25Retriever()
dense = DenseRetriever()

corpus = load_corpus()

corpus["_id"] = corpus["_id"].astype(str)

corpus_by_id = corpus.set_index("_id")


# --------------------------------------------------------------
# Hybrid retrieval
# --------------------------------------------------------------


def hybrid_topk(
    query: str,
    candidate_k: int = CANDIDATE_K,
) -> list[str]:
    """
    Retrieve candidates using BM25 + dense retrieval,
    then fuse the rankings using RRF.
    """

    results = hybrid_candidates(
        query,
        bm25,
        dense,
        candidate_k=candidate_k,
    )

    return [doc_id for doc_id, _ in results]


# --------------------------------------------------------------
# Hybrid + reranking
# --------------------------------------------------------------


def reranked_topk(
    query: str,
    candidate_k: int = CANDIDATE_K,
    k: int = TOP_K,
) -> list[str]:
    """
    Retrieve candidates using BM25 + Dense + RRF,
    then rerank them using the BGE reranker.
    """

    candidates = hybrid_topk(
        query,
        candidate_k=candidate_k,
    )

    reranked = rerank_with_bge(
        query=query,
        candidate_ids=candidates,
        corpus_by_id=corpus_by_id,
        k=k,
    )

    return [doc_id for doc_id, _ in reranked]


# --------------------------------------------------------------
# Evaluate
# --------------------------------------------------------------


def main() -> None:

    # ----------------------------------------------------------
    # NDCG scores
    # ----------------------------------------------------------

    ndcg_results: dict[str, list[float]] = defaultdict(list)

    # ----------------------------------------------------------
    # Recall scores
    #
    # Only retrieval methods are included here because Recall@K
    # is being used to diagnose candidate retrieval quality.
    # ----------------------------------------------------------

    recall_results: dict[str, dict[int, list[float]]] = {
        "BM25": {k: [] for k in RECALL_KS},
        "Dense": {k: [] for k in RECALL_KS},
        "Hybrid (RRF)": {k: [] for k in RECALL_KS},
    }

    # ----------------------------------------------------------
    # Process queries
    # ----------------------------------------------------------

    for _, row in tqdm(
        sample.iterrows(),
        total=len(sample),
        desc="Evaluating",
    ):
        query_id = str(row["_id"])
        query_text = str(row["text"])

        relevant = qrels[query_id]

        # ======================================================
        # BM25
        # ======================================================

        bm25_results = bm25.search(
            query_text,
            k=RETRIEVAL_K,
        )

        bm25_ids = [doc_id for doc_id, _ in bm25_results]

        # NDCG@10
        ndcg_results["BM25"].append(
            ndcg_at_k(
                bm25_ids,
                relevant,
                k=TOP_K,
            )
        )

        # Recall@K
        for k in RECALL_KS:
            recall_results["BM25"][k].append(
                recall_at_k(
                    bm25_ids,
                    relevant,
                    k,
                )
            )

        # ======================================================
        # Dense
        # ======================================================

        dense_results = dense.search(
            query_text,
            k=RETRIEVAL_K,
        )

        dense_ids = [doc_id for doc_id, _ in dense_results]

        # NDCG@10
        ndcg_results["Dense"].append(
            ndcg_at_k(
                dense_ids,
                relevant,
                k=TOP_K,
            )
        )

        # Recall@K
        for k in RECALL_KS:
            recall_results["Dense"][k].append(
                recall_at_k(
                    dense_ids,
                    relevant,
                    k,
                )
            )

        # ======================================================
        # Hybrid / RRF
        # ======================================================

        hybrid_ids = hybrid_topk(
            query_text,
            candidate_k=RETRIEVAL_K,
        )

        # NDCG@10
        ndcg_results["Hybrid (RRF)"].append(
            ndcg_at_k(
                hybrid_ids,
                relevant,
                k=TOP_K,
            )
        )

        # Recall@K
        for k in RECALL_KS:
            recall_results["Hybrid (RRF)"][k].append(
                recall_at_k(
                    hybrid_ids,
                    relevant,
                    k,
                )
            )

        # ======================================================
        # Hybrid + BGE Reranker
        # ======================================================

        reranked_ids = reranked_topk(
            query_text,
            candidate_k=CANDIDATE_K,
            k=TOP_K,
        )

        ndcg_results["Hybrid + BGE Reranker"].append(
            ndcg_at_k(
                reranked_ids,
                relevant,
                k=TOP_K,
            )
        )

    # ----------------------------------------------------------
    # Print NDCG@10
    # ----------------------------------------------------------

    print()

    print(f"NDCG@{TOP_K} ×100 on FiQA ({len(sample)} test queries)")

    print("-" * 55)

    for method, scores in ndcg_results.items():
        mean_score = np.mean(scores)

        print(f"  {method:<30} {mean_score * 100:.2f}")

    # ----------------------------------------------------------
    # Print Recall@K
    # ----------------------------------------------------------

    print()

    print(f"Recall@K ×100 on FiQA ({len(sample)} test queries)")

    print("-" * 75)

    print(f"  {'Method':<25}{'R@10':>10}{'R@50':>10}{'R@100':>10}{'R@200':>10}")

    print("-" * 75)

    for method, scores_by_k in recall_results.items():
        print(
            f"  {method:<25}"
            f"{np.mean(scores_by_k[10]) * 100:>10.2f}"
            f"{np.mean(scores_by_k[50]) * 100:>10.2f}"
            f"{np.mean(scores_by_k[100]) * 100:>10.2f}"
            f"{np.mean(scores_by_k[200]) * 100:>10.2f}"
        )


# --------------------------------------------------------------
# Entry point
# --------------------------------------------------------------

if __name__ == "__main__":
    main()
