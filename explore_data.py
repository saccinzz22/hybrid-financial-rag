from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data" / "fiqa"

corpus = pd.read_parquet(DATA_DIR / "corpus.parquet")
queries = pd.read_parquet(DATA_DIR / "queries.parquet")
qrels = pd.read_parquet(DATA_DIR / "qrels.parquet")


def find_columns():
    print("Corpus columns:", corpus.columns.tolist())
    print("Queries columns:", queries.columns.tolist())
    print("Qrels columns:", qrels.columns.tolist())


def print_preview():
    print("Corpus:")
    print(corpus.head(2))
    print()

    print("Queries:")
    print(queries.head(2))
    print()

    print("Qrels:")
    print(qrels.head(5))
    print()

    print(f"Number of documents: {len(corpus)}")
    print(f"Number of queries: {len(queries)}")
    print(f"Number of relevance judgments: {len(qrels)}")


# print_preview()
find_columns()
# print(corpus["text"].iloc[0])
# print(queries["text"].iloc[0])
# print(qrels.iloc[0])

# Filter the queries to include only test queries
test_query_ids = set(qrels["query-id"].astype(str))
test_queries = queries[queries["_id"].astype(str).isin(test_query_ids)]
# print(f"Number of queries(test, with qrels): {len(test_queries)}")

query = test_queries.iloc[0]
print("\n Example Query")
print(f" _id: {query['_id']}")
print(f" text: {query['text']}")
relevant = qrels[qrels["query-id"].astype(str) == str(query["_id"])]
print(f"\n Relevant docs for this query: {list(relevant['corpus-id'])}")
