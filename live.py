"""Single-worker search with memory-mapped indexes and batched pair scoring."""

import json
import re
import sqlite3
import threading
from time import perf_counter

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from build_live import LIVE, VECTORS
from utils.fusion import reciprocal_rank_fusion


class Model:
    def __init__(self, name, limit):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        opt.inter_op_num_threads = 1
        opt.enable_cpu_mem_arena = False
        opt.enable_mem_pattern = False
        opt.add_session_config_entry("session.disable_prepacking", "1")
        self.session = ort.InferenceSession(
            str(LIVE / name / "model_quantized.onnx"),
            opt,
            providers=["CPUExecutionProvider"],
        )
        self.tok = Tokenizer.from_file(str(LIVE / name / "tokenizer.json"))
        self.tok.enable_truncation(max_length=limit)
        self.tok.enable_padding()

    def run(self, texts):
        tokens = self.tok.encode_batch(texts)
        fields = {
            "input_ids": "ids",
            "attention_mask": "attention_mask",
            "token_type_ids": "type_ids",
        }
        feed = {
            x.name: np.asarray(
                [getattr(t, fields[x.name]) for t in tokens], dtype=np.int64
            )
            for x in self.session.get_inputs()
        }
        return self.session.run(None, feed)[0]


class Search:
    def __init__(self):
        self.lock = threading.Lock()
        self.ids = json.loads((LIVE / "ids.json").read_text())
        self.vocab = json.loads((LIVE / "bm25/vocab.index.json").read_text())
        self.ptr, self.pos, self.values = [
            np.load(LIVE / f"bm25/{k}.csc.index.npy", mmap_mode="r")
            for k in ("indptr", "indices", "data")
        ]
        self.mat = np.load(VECTORS, mmap_mode="r")
        if self.mat.shape != (len(self.ids), 768):
            raise ValueError("Bad index")
        self.norm = np.concatenate(
            [
                np.linalg.norm(self.mat[i : i + 1024].astype("f"), axis=1)
                for i in range(0, len(self.ids), 1024)
            ]
        )
        self.encoder = Model("encoder", 128)
        self.cross = Model("reranker", 192)

    def sparse(self, q):
        scores = np.zeros(len(self.ids), dtype="f")
        for term in re.findall(r"\w+", q.lower()):
            if term in self.vocab:
                j = self.vocab[term]
                a, b = self.ptr[j : j + 2]
                scores[self.pos[a:b]] += self.values[a:b]
        return [
            (self.ids[i], float(scores[i]))
            for i in np.argsort(-scores)[:50]
            if scores[i] > 0
        ]

    def dense(self, q):
        v = self.encoder.run(
            ["Represent this sentence for searching relevant passages: " + q]
        )[0, 0]
        v = v / np.linalg.norm(v)
        # Chunked dot products avoid expanding the whole int8 matrix to float32.
        scores = (
            np.concatenate(
                [
                    np.einsum("ij,j->i", self.mat[i : i + 2048], v, dtype=np.float32)
                    for i in range(0, len(self.ids), 2048)
                ]
            )
            / self.norm
        )
        return [(self.ids[i], float(scores[i])) for i in np.argsort(-scores)[:100]]

    def run(self, q, method="hybrid", limit=5, compare=False):
        start = perf_counter()
        rankings = {}
        if method != "dense" or compare:
            rankings["bm25"] = self.sparse(q)
        if method != "bm25" or compare:
            rankings["dense"] = self.dense(q)
        if len(rankings) == 2:
            rankings["hybrid"] = reciprocal_rank_fusion(
                [[x for x, _ in v] for v in rankings.values()], [0.15, 0.85], 5
            )
        ids = {x for v in rankings.values() for x, _ in v[:10]}
        con = sqlite3.connect(f"file:{LIVE}/passages.db?mode=ro", uri=True)
        try:
            texts = {
                i: con.execute("select body from docs where id=?", (i,)).fetchone()[0]
                for i in ids
            }
        finally:
            con.close()
        if method == "rerank" or compare:
            pool = [x for x, _ in rankings["hybrid"][:10]]
            logits = []
            for j in range(0, len(pool), 2):
                logits.extend(
                    self.cross.run([(q, texts[i][:2500]) for i in pool[j : j + 2]])
                    .reshape(-1)
                    .tolist()
                )
            rankings["rerank"] = sorted(zip(pool, logits), key=lambda x: -x[1])

        def show(rows):
            return [
                {
                    "id": i,
                    "score": round(v, 6),
                    "text": re.sub(
                        r"(?i)\b(?:AIza[\w-]{35}|sk-[\w-]{30,}|[\w.+-]+@[\w.-]+\.[a-z]{2,})",
                        "[redacted]",
                        texts[i][:3500],
                    ),
                }
                for i, v in rows[:limit]
            ]

        docs = show(rankings[method])
        return {
            "method": method,
            "documents": docs,
            "count": len(docs),
            "latency_ms": round((perf_counter() - start) * 1000, 2),
            "comparison": {m: show(v) for m, v in rankings.items()} if compare else {},
        }
