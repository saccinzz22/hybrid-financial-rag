"""Run at build time only. The service never downloads or embeds documents."""

import hashlib, json, os, sqlite3
from pathlib import Path

import httpx
import numpy as np

ROOT = Path("indexes")
LIVE = ROOT / "live"
VECTORS = ROOT / "fiqa-int8.npy"
ID_HASH = "736a954b6d212e4a7bf34039dd7799730d78c581996c99ce6c3adab4ff059f2e"
VECTOR_HASH = "4c3c96b4a79589f8524e7fc89e84dd16c35d7666f2f838e6fe150ce2198de155"
MODELS = {
    "encoder": "Xenova/bge-base-en-v1.5/resolve/4d6cd88e18e51a5e020c2c305726d76ada9c03cf",
    "reranker": "Xenova/ms-marco-MiniLM-L-6-v2/resolve/a09144355adeed5f58c8ed011d209bf8ee5a1fec",
}


def get(path, url, headers=None):
    if path.exists():
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with httpx.stream(
        "GET", url, headers=headers, follow_redirects=True, timeout=100
    ) as r:
        if r.status_code != 200:
            raise RuntimeError(f"Download failed for {path.name} ({r.status_code})")
        with path.with_suffix(".part").open("wb") as f:
            for buf in r.iter_bytes():
                f.write(buf)
        path.with_suffix(".part").replace(path)


def main():
    import bm25s
    import pyarrow.parquet as pq

    LIVE.mkdir(exist_ok=True, parents=True)
    for k, v in MODELS.items():
        for file in ["tokenizer.json", "onnx/model_quantized.onnx"]:
            get(LIVE / k / Path(file).name, f"https://huggingface.co/{v}/{file}")
    src = Path("data/fiqa/corpus.parquet")
    get(
        src,
        "https://huggingface.co/datasets/BeIR/fiqa/resolve/979c07a7cb5ccc6ca009792241fa1250b98055dd/corpus/corpus-00000-of-00001.parquet",
    )
    table = pq.read_table(src, columns=["_id", "text"])
    ids = list(map(str, table.column("_id").to_pylist()))
    if hashlib.sha256("\n".join(ids).encode()).hexdigest() != ID_HASH:
        raise ValueError("Corpus order changed")
    if (ROOT / "dense/embeddings.npy").exists():
        if (ROOT / "dense/doc_ids.txt").read_text().splitlines() != ids:
            raise ValueError("Index order changed")
        x = np.load(ROOT / "dense/embeddings.npy")
        np.save(
            VECTORS,
            np.round(127 * x / np.max(abs(x), axis=1, keepdims=True)).astype("int8"),
        )
    else:
        url = (
            os.environ["SUPABASE_URL"]
            + "/storage/v1/object/authenticated/fiqa-private-vectors/part-a"
        )
        key = os.environ["SUPABASE_SERVICE_KEY"]
        with VECTORS.open("wb") as out:
            for suffix in "abcdefghijkl":
                path = ROOT / ("part-a" + suffix)
                get(
                    path,
                    url + suffix,
                    {"apikey": key, "Authorization": "Bearer " + key},
                )
                out.write(path.read_bytes())
        if hashlib.sha256(VECTORS.read_bytes()).hexdigest() != VECTOR_HASH:
            raise ValueError("Unexpected vector artifact")
    texts = table.column("text").to_pylist()
    with sqlite3.connect(LIVE / "passages.db") as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS docs(id TEXT PRIMARY KEY, body TEXT NOT NULL)"
        )
        db.executemany("INSERT OR REPLACE INTO docs VALUES(?,?)", zip(ids, texts))
    (LIVE / "ids.json").write_text(json.dumps(ids))
    k, b, stop, regex = json.loads(Path("results/development.json").read_text())[
        "selected"
    ]["bm25"]
    bm = bm25s.BM25(k1=k, b=b)
    bm.index(
        bm25s.tokenize(texts, stopwords=stop, token_pattern=regex, show_progress=False),
        show_progress=False,
    )
    bm.save(str(LIVE / "bm25"))


if __name__ == "__main__":
    main()
