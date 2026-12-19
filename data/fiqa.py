from pathlib import Path
from datasets import load_dataset

DATA_DIR = Path(__file__).parent / "fiqa"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def main():
    corpus = load_dataset("BeIR/fiqa", "corpus", split="corpus")
    queries = load_dataset("BeIR/fiqa", "queries", split="queries")
    qrels = load_dataset("BeIR/fiqa-qrels", split="test")

    corpus.to_parquet(DATA_DIR / "corpus.parquet")
    queries.to_parquet(DATA_DIR / "queries.parquet")
    qrels.to_parquet(DATA_DIR / "qrels.parquet")
    load_dataset("BeIR/fiqa-qrels", split="validation").to_parquet(
        DATA_DIR / "dev.parquet"
    )

    print(f"Corpus: {len(corpus)} docs")
    print(f"Queries: {len(queries)} queries")
    print(f"Qrels: {len(qrels)} judgments")


if __name__ == "__main__":
    main()
