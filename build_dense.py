from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "fiqa"
INDEX_DIR = BASE_DIR / "indexes" / "dense"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "BAAI/bge-base-en-v1.5"
BATCH_SIZE = 32

# Load corpus
corpus = pd.read_parquet(DATA_DIR / "corpus.parquet")
doc_ids = corpus["_id"].tolist()

# Handle empty documents
doc_texts = [
    text.strip() if isinstance(text, str) and text.strip() else "[empty document]"
    for text in corpus["text"].tolist()
]
print(f"Loaded {len(doc_texts)} documents")

# Load embedding model
print(f"Loading embedding model: {MODEL_NAME}")
model = SentenceTransformer(MODEL_NAME)
print("Model loaded successfully")

# Generate corpus embeddings
embeddings_path = INDEX_DIR / "embeddings.npy"
if embeddings_path.exists():
    print(f"Loading existing embeddings from {embeddings_path}")
    mapping = INDEX_DIR / "doc_ids.txt"
    if not mapping.exists() or mapping.read_text().splitlines() != doc_ids:
        raise ValueError(
            "Cached embeddings do not match document order. Rebuild in a clean index directory."
        )
    doc_embeddings = np.load(embeddings_path)
    if doc_embeddings.shape != (len(doc_ids), 768):
        raise ValueError("Incompatible cached embedding shape")
else:
    print("Generating embeddings for the entire corpus...")
    doc_embeddings = model.encode(
        doc_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    doc_embeddings = doc_embeddings.astype(np.float32)
    np.save(embeddings_path, doc_embeddings)
    print(f"Saved embeddings to {embeddings_path}")

# Save document ID mapping
doc_ids_path = INDEX_DIR / "doc_ids.txt"
doc_ids_path.write_text("\n".join(doc_ids))
print(f"Saved document IDs to {doc_ids_path}")

print("\nDense index ready.")
print(f"Number of documents : {len(doc_embeddings)}")
print(f"Embedding dimension : {doc_embeddings.shape[1]}")
print(f"Embedding shape     : {doc_embeddings.shape}")
