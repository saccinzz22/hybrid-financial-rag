# Folio Research · Hybrid financial QA

**[Live app](https://hybrid-financial-rag-s22.vercel.app)** · [Render mirror](https://hybrid-financial-rag-s22.onrender.com) · [API reference](https://hybrid-financial-rag-s22.onrender.com/docs) · [Health](https://hybrid-financial-rag-s22.onrender.com/health)

The Vercel dashboard loads independently. The first calculation or search after inactivity can take 60–90 seconds while the free Render API wakes up.

Explore historical financial questions across 57,638 [BEIR FiQA-2018](https://huggingface.co/datasets/BeIR/fiqa) passages. Compare exact terms with semantic matches, inspect ranked evidence and follow quotations to the original document IDs. Educational retrieval research only. The discussion archive can be wrong or outdated.

![Question, cited extracts and ranked evidence](docs/research.png)

```mermaid
flowchart LR
  UI[Next.js] --> API[FastAPI]
  API --> A[BM25 postings]
  API --> B[Normalized BGE vectors]
  A --> F[Weighted rank fusion]
  B --> F
  F --> R[Optional cross-encoder]
  R --> E[Passages and cited extracts]
  E --> UI
  API --> S[Supabase daily method counts]
```

## What changed

The research implementation in utils/ keeps the original bm25s, Sentence Transformers, reciprocal rank fusion and FlagEmbedding pipeline. The dataset loader now writes to the directory the search code reads. The benchmark checks document order, relevance labels, vector norms, split separation and duplicate ranks. It selects on all 500 validation queries before scoring the 648 test queries. Four lexical recipes, two query prefixes and 48 fusion settings are in [development.json](results/development.json).

The chosen recipe uses BM25 with k1 0.9, b 0.6, single-character words and no stop list. Retaining the BGE query instruction improved validation NDCG from 41.23 to 42.23. Fusion sums weight / (5 + rank) for the first 50 sparse and 100 dense hits with weights 0.15 and 0.85. The historical recipe uses 0.30 and 0.70, constant 20 and two lists of 200.

## Retrieval quality

All scores ×100. Each row below uses the same 648 judged questions. Warm local timings include query encoding where needed. The research run used Apple silicon and MPS. [All ranks and timings](results/full.json) · [CPU path](results/serving.json)

|Method|NDCG@10|MRR@10|Recall@10|Recall@50|Mean / p95 ms|
|---|---:|---:|---:|---:|---:|
|BM25|23.26|28.75|29.55|44.62|0.68 / 0.98|
|BGE base v1.5|40.62|48.54|48.14|66.63|30.93 / 37.14|
|Original fusion|40.06|47.00|49.16|66.51|31.76 / 38.07|
|Selected fusion|41.06|48.51|48.95|67.45|29.22 / 36.84|

The 2.50% relative NDCG gain costs some recall. R@200 falls from 79.16 to 76.10 because the selected pools contain at most 150 unique hits. Sequential timings can include warm-up effects. The [original seed-42 sample](results/historical.json) is a separate comparison. Prior exposure during tuning is unknown. On those 50 queries, [replay](results/sample.json) reproduced 28.01 / 35.41 / 39.17 for sparse, dense and original fusion. Selected fusion fell to 36.77 and reached 38.21 after rescoring 20 candidates with BGE v2-m3, batch 8, limit 256 tokens. A fresh [depth-100 replay](results/reproduced.json) of the original BGE reranker scored 40.5727, matching the historical 40.57. Mean latency was 28,109.75 ms, p95 was 33,352.77 ms and peak process RSS reached 3,074 MiB.

**Serving path.** live.py uses quantized ONNX BGE queries and signed 8-bit versions of the same 768-dimensional document vectors. Memory-mapped postings and vectors avoid loading the corpus into Python objects. SQLite serves only the selected passages. The CPU MiniLM cross-encoder rescores ten hits. Local CPU NDCG is 23.96 / 40.04 / 40.69 / 39.43. Hybrid remains the default. Comparing all four took 329 ms mean and 374 ms p95 locally. These benchmarks measure rankings only. No generation quality score is claimed.

## Reproduce

Python 3.12, uv and Node 22. The first run downloads public datasets and models. Keep several GB free. Indexing all passages takes time.

```sh
uv sync --frozen
uv run --frozen python data/fiqa.py
uv run --frozen python build_bm25.py
uv run --frozen python build_dense.py
uv run --frozen python benchmark.py
uv run --frozen python reproduce_reranker.py
uv venv .demo --python 3.12
uv pip install --python .demo/bin/python -r requirements-demo.txt pytest
.demo/bin/python build_live.py
.demo/bin/python score_live.py
.demo/bin/python -m pytest -q tests
(cd web && npm ci && npm run build)
.demo/bin/python -m uvicorn demo:app --port 8000
```

Open http://localhost:8000 and /docs. POST /ask, /search or /compare with `{"question":"What is an emergency fund?","method":"hybrid","limit":5}`. Methods are bm25, dense, hybrid and rerank. GET /health, /model-info and /metrics expose readiness and evaluation. Copy updated results/{full,sample,serving}.json into web/app before rebuilding the dashboard.

## Deployment and safety

Use render.yaml with bash build.sh and one worker. The hosted builder downloads pinned public model conversions and the original corpus. For a new installation run build_live.py locally after indexing. Split indexes/fiqa-int8.npy into 4,000,000-byte pieces with `split -b 4000000 indexes/fiqa-int8.npy part-`. Upload part-aa through part-al to a **private** Supabase bucket fiqa-private-vectors. Set VECTOR_HASH in build_live.py to the trusted local file's SHA-256 if regenerated on different hardware. Apply supabase/001_counts.sql and configure the backend-only variables from .env.example. For a separate Vercel frontend use web/ with NEXT_PUBLIC_API_URL and allow that exact origin on the API. The free service can sleep between requests.

The default extractive path chooses sentences with matching question terms. Optional Gemini 3.1 Flash-Lite synthesis requires a free-only project, GEMINI_API_KEY and GEMINI_FREE_ONLY=1. It sends only the question and shortlisted sentences. The response contains a short summary and candidate indices. Server code maps indices to genuine excerpts, filters unsupported numbers and checks word overlap. These checks cannot establish entailment. Ten generation attempts per process per UTC day, reset on restart. On failure the service uses the local extraction path. Support filtering is heuristic and may miss paraphrases or return irrelevant extracts. Future work includes independent answer-quality judgments and larger reranking studies.

Source excerpts are truncated and attributed by ID under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Model sources include [BGE base](https://huggingface.co/BAAI/bge-base-en-v1.5), [BGE reranker](https://huggingface.co/BAAI/bge-reranker-v2-m3) and [MiniLM](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2). Weights, vectors, raw data and indexes stay outside Git.
