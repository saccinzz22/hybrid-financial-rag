"""Reconstruct the original 100-candidate BGE run separately from selection."""

import json, resource, sys
from time import perf_counter
from benchmark import split, measure, summarize, fuse, OUT
from utils.retrievers import BM25Retriever, DenseRetriever, load_corpus
from utils.reranker import rerank_with_bge


def main():
    samples = json.loads((OUT / "sample.json").read_text())
    bm, dense = BM25Retriever(), DenseRetriever()
    corpus = load_corpus().set_index("_id")
    questions = {qid: (q, t) for qid, q, t in split("test")}
    rows = []
    for qid in samples["query_ids"]:
        q, t = questions[qid]
        start = perf_counter()
        a, b = ([x for x, _ in r.search(q, 100)] for r in (bm, dense))
        ranked = fuse(a, b, (20, 0.3, 100, 100))[:100]
        result = [x for x, _ in rerank_with_bge(q, ranked, corpus, 100)]
        rows.append(measure(result, t) + [(perf_counter() - start) * 1000])
        print(len(rows), flush=True)
    result = summarize(rows)
    del result["r200"]
    (OUT / "reproduced.json").write_text(
        json.dumps(
            {
                "n": len(rows),
                "seed": 42,
                "depth": 100,
                "scores": {"Original RRF + BGE": result},
                "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / (1048576 if sys.platform == "darwin" else 1024),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
