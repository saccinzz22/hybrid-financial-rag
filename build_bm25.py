from pathlib import Path
import bm25s
import pandas as pd

DATA_DIR = Path(__file__).parent / "data" / "fiqa"
INDEX_DIR = Path(__file__).parent / "indexes" / "bm25"

# Loading corpus
corpus = pd.read_parquet(DATA_DIR / "corpus.parquet")
doc_id = corpus["_id"].tolist()
doc_text = corpus["text"].tolist()
# print(f"Indexing {len(doc_text)} documents with BM25")

# Tokenize and build Index
tokens = bm25s.tokenize(doc_text, stopwords="en")
# print(tokens.ids[:1])
# print(list(tokens.vocab.items())[:10])

retriever = bm25s.BM25()
retriever.index(tokens)

# Persists index to disc
INDEX_DIR.mkdir(parents=True, exist_ok=True)
retriever.save(str(INDEX_DIR))
(INDEX_DIR / "doc_ids.txt").write_text(
    "\n".join(doc_id)
)  # To map doc_ids to bm25 position
