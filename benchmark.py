"""Select on validation only. Preserve the original FiQA query order and sample."""

import json, math, platform, resource, sys
from itertools import product
from pathlib import Path
from time import perf_counter as clock
import numpy as np
import pandas as pd
import bm25s
from utils.retrievers import BM25Retriever, DenseRetriever, DATA_DIR, load_corpus
from utils.fusion import reciprocal_rank_fusion

OUT = Path("results")
OUT.mkdir(exist_ok=True)


def measure(ranking, truth):
    rel = [int(x in truth) for x in ranking]
    dcg = sum(x / math.log2(2 + i) for i, x in enumerate(rel[:10]))
    ideal = sum(1 / math.log2(2 + i) for i in range(min(10, len(truth))))
    return [
        dcg / ideal,
        next((1 / (i + 1) for i, r in enumerate(rel[:10]) if r), 0),
        *[sum(rel[:k]) / len(truth) for k in (10, 50, 100, 200)],
    ]


def summarize(rows):
    a = np.array(rows)
    return dict(
        zip(
            ["ndcg10", "mrr10", "r10", "r50", "r100", "r200"],
            np.round(a[:, :6].mean(axis=0) * 100, 4),
        )
    ) | {
        "mean_ms": round(a[:, 6].mean(), 2),
        "p95_ms": round(np.percentile(a[:, 6], 95), 2),
    }


def split(name):
    path = DATA_DIR / ("dev.parquet" if name == "dev" else "qrels.parquet")
    if not path.exists() and name == "dev":
        from datasets import load_dataset

        load_dataset("BeIR/fiqa-qrels", split="validation").to_parquet(str(path))
    df = pd.read_parquet(path)
    assert set(df.score) == {1}
    labels = {
        str(q): set(g["corpus-id"].astype(str)) for q, g in df.groupby("query-id")
    }
    queries = pd.read_parquet(DATA_DIR / "queries.parquet")
    subset = queries[queries._id.astype(str).isin(labels)]
    assert len(subset) == len(labels)
    return [
        (str(q), str(text), labels[str(q)]) for q, text in zip(subset._id, subset.text)
    ]


def write(name, result):
    (OUT / (name + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(name, result.get("scores", result.get("selected")), flush=True)


def fuse(a, b, params):
    k, w, sa, sb = params
    return [x for x, _ in reciprocal_rank_fusion([a[:sa], b[:sb]], [w, 1 - w], k)][:200]


def run():
    dev, test = split("dev"), split("test")
    assert set(x[0] for x in dev).isdisjoint(x[0] for x in test)
    corpus = load_corpus()
    ids = corpus._id.astype(str).tolist()
    assert len(ids) == len(set(ids)) == 57638
    assert set.union(*[r for _, _, r in dev + test]) <= set(ids)
    bm, dense = BM25Retriever(), DenseRetriever()
    assert ids == bm.doc_ids == dense.doc_ids
    assert dense.doc_embeddings.shape == (len(ids), 768)
    np.testing.assert_allclose(
        np.linalg.norm(dense.doc_embeddings, axis=1), 1, atol=1e-4
    )

    def sparse(index, q, stop="en", pattern=r"(?u)\b\w\w+\b"):
        tok = bm25s.tokenize(
            [q], stopwords=stop, token_pattern=pattern, show_progress=False
        )
        pos, _ = index.retrieve(tok, k=200, show_progress=False)
        return [ids[j] for j in pos[0]]

    prefix = "Represent this sentence for searching relevant passages: "

    def encode(queries, instruction):
        return dense.model.encode(
            [instruction + q for _, q, _ in queries],
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def top(v):
        return [ids[j] for j in np.argsort(-(dense.doc_embeddings @ v))[:200]]

    base = [20, 0.3, 200, 200]
    seed = 42
    sample_idx = pd.Series(range(len(test))).sample(50, random_state=seed).tolist()
    meta = {
        "seed": seed,
        "machine": platform.machine(),
        "platform": platform.system(),
        "device": str(dense.model.device),
        "documents": len(ids),
        "dev_n": len(dev),
        "test_n": len(test),
    }
    print(meta, flush=True)

    def devscore(rows):
        return round(
            100 * np.mean([measure(r, t)[0] for r, (_, _, t) in zip(rows, dev)]), 5
        )

    variants = {}
    for ins in [prefix, ""]:
        ranks = [top(v) for v in encode(dev, ins)]
        variants[ins] = (devscore(ranks), ranks)
    instruction = max(variants, key=lambda k: variants[k][0])
    dense_dev = variants[instruction][1]
    lexical = []
    configs = [
        (1.5, 0.75, "en", r"(?u)\b\w\w+\b"),
        (1.2, 0.45, "en", r"(?u)\b\w\w+\b"),
        (0.9, 0.6, None, r"(?u)\b\w+\b"),
        (1.2, 0.55, "en", r"(?u)\b\w+(?:[.-]\w+)*\b"),
    ]
    for n, (k, b, stop, pattern) in enumerate(configs):
        if n == 0:
            index = bm.retriever
        else:
            tokens = bm25s.tokenize(
                corpus.text.tolist(),
                stopwords=stop,
                token_pattern=pattern,
                show_progress=False,
            )
            index = bm25s.BM25(k1=k, b=b)
            index.index(tokens, show_progress=False)
            del tokens
        rows = [sparse(index, q, stop, pattern) for _, q, _ in dev]
        score = devscore(rows)
        lexical.append(score)
        print("BM25 dev", n, score, flush=True)
        if n == 0 or score > best:
            best, idx, winning, lex_dev = score, n, index, rows
    grid = []
    for param in product([5, 20, 60], [0.15, 0.3, 0.45, 0.6], [50, 200], [100, 200]):
        grid.append(
            (devscore([fuse(a, b, param) for a, b in zip(lex_dev, dense_dev)]), param)
        )
    grid.sort(key=lambda x: -x[0])
    chosen = grid[0][1]
    selected = {"bm25": configs[idx], "instruction": instruction, "rrf": chosen}
    write(
        "development",
        dict(
            **meta,
            lexical=lexical,
            configs=configs,
            dense={k: v[0] for k, v in variants.items()},
            grid=grid,
            selected=selected,
        ),
    )
    rows = {name: [] for name in ["BM25", "Dense", "Original RRF", "Selected RRF"]}
    candidates = []
    for i, (_, q, t) in enumerate(test):
        start = clock()
        a = sparse(bm.retriever, q)
        at = clock()
        b = top(encode([test[i]], prefix)[0])
        bt = clock()
        original = fuse(a, b, base)
        total = clock() - start
        rows["BM25"].append(measure(a, t) + [1000 * (at - start)])
        rows["Dense"].append(measure(b, t) + [1000 * (bt - at)])
        rows["Original RRF"].append(measure(original, t) + [1000 * total])
        start = clock()
        c = sparse(winning, q, *configs[idx][2:])
        d = top(encode([test[i]], instruction)[0])
        ranking = fuse(c, d, chosen)
        ms = (clock() - start) * 1000
        rows["Selected RRF"].append(measure(ranking, t) + [ms])
        candidates.append(ranking)
        if i % 100 == 0:
            print("test", i, flush=True)
    meta["peak_rss_mib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1048576 if sys.platform == "darwin" else 1024)
    )
    write(
        "full",
        dict(**meta, n=len(test), scores={k: summarize(v) for k, v in rows.items()}),
    )
    subset = {k: summarize([v[i] for i in sample_idx]) for k, v in rows.items()}
    write(
        "sample",
        dict(
            **meta,
            n=len(sample_idx),
            query_ids=[test[i][0] for i in sample_idx],
            scores=subset,
        ),
    )
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch

    name = "BAAI/bge-reranker-v2-m3"
    tok = AutoTokenizer.from_pretrained(name)
    device = dense.model.device
    model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
    if device.type != "cpu":
        model.half()
    text = dict(zip(ids, corpus.text))

    def rerank(q, ranking, depth):
        scores = []
        with torch.inference_mode():
            for j in range(0, depth, 8):
                pairs = [[q, text[x]] for x in ranking[j : min(j + 8, depth)]]
                batch = tok(
                    pairs,
                    padding=True,
                    truncation="only_second",
                    max_length=256,
                    return_tensors="pt",
                ).to(device)
                scores.extend(model(**batch).logits.flatten().float().cpu().tolist())
        return [ranking[j] for j in np.argsort(-np.asarray(scores))] + ranking[depth:]

    rr = []
    short = []
    for i in sample_idx:
        _, q, t = test[i]
        start = clock()
        r = rerank(q, candidates[i], 20)
        rr.append(
            measure(r, t) + [rows["Selected RRF"][i][-1] + (clock() - start) * 1000]
        )
        print("reranked", len(rr), flush=True)
    subset["Selected RRF + BGE"] = summarize(rr)
    meta["peak_rss_mib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1048576 if sys.platform == "darwin" else 1024)
    )
    write(
        "sample",
        dict(
            **meta,
            n=len(sample_idx),
            query_ids=[test[i][0] for i in sample_idx],
            depth=20,
            batch=8,
            max_length=256,
            scores=subset,
        ),
    )


if __name__ == "__main__":
    run()
