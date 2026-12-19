"""Evaluate the exact CPU serving path. Credit only ranks actually returned."""

from collections import defaultdict
import json, sys, resource
import pyarrow.parquet as pq
import numpy as np
from pathlib import Path
from live import Search


def evaluate():
    s = Search()
    rows = defaultdict(list)
    qrels = defaultdict(set)
    for r in pq.read_table("data/fiqa/qrels.parquet").to_pylist():
        if r["score"] > 0:
            qrels[str(r["query-id"])].add(str(r["corpus-id"]))
    for q in pq.read_table("data/fiqa/queries.parquet").to_pylist():
        t = qrels.get(str(q["_id"]))
        if not t:
            continue
        reply = s.run(q["text"], "rerank", 10, True)
        for m, v in reply["comparison"].items():
            hits = np.array([d["id"] in t for d in v])
            discount = 1 / np.log2(2 + np.arange(10))
            rows[m].append(
                [
                    100 * hits @ discount[: len(hits)] / sum(discount[: len(t)]),
                    100 / (1 + np.argmax(hits)) if hits.any() else 0,
                    100 * hits.sum() / len(t),
                    reply["latency_ms"],
                ]
            )
        if len(rows["dense"]) % 50 == 0:
            print(len(rows["dense"]), flush=True)
    result = {}
    for m, a in rows.items():
        result[m] = dict(
            zip(["ndcg10", "mrr10", "r10"], np.round(np.mean(a, axis=0)[:3], 4))
        )
    latency = np.array(rows["dense"])[:, 3]
    out = {
        "n": len(latency),
        "scores": result,
        "compare_mean_ms": round(latency.mean(), 2),
        "compare_p95_ms": round(np.percentile(latency, 95), 2),
        "process_mib_including_pyarrow": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1048576 if sys.platform == "darwin" else 1024)
        ),
    }
    Path("results/serving.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    evaluate()
