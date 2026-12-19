import os
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, ConfigDict, Field
from service_limits import configure, count
from live import Search
from answers import answer


@asynccontextmanager
async def lifespan(app):
    try:
        app.state.engine = Search()
    except (OSError, ValueError):
        app.state.engine = None
    yield


app = FastAPI(title="FiQA evidence retrieval", lifespan=lifespan)


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=3, max_length=300)
    method: Literal["bm25", "dense", "hybrid", "rerank"] = "hybrid"
    limit: int = Field(default=5, ge=1, le=10)


@app.get("/health")
def health():
    if app.state.engine is None:
        raise HTTPException(503, "Index unavailable")
    return {"ready": True, "documents": len(app.state.engine.ids)}


@app.get("/model-info")
def models():
    return {
        "encoder": "BGE base English 1.5 · int8",
        "reranker": "MS MARCO MiniLM L6 · int8",
        "summary_model": os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite"),
        "gemini": bool(
            os.getenv("GEMINI_API_KEY") and os.getenv("GEMINI_FREE_ONLY") == "1"
        ),
    }


@app.get("/metrics")
def metrics():
    return {p.stem: json.loads(p.read_text()) for p in Path("results").glob("*.json")}


def retrieve(data, tasks, compare=False):
    health()
    if not re.search("[A-Za-z]", data.question):
        raise HTTPException(422, "Enter a financial question in English.")
    engine = app.state.engine
    if not engine.lock.acquire(timeout=2):
        raise HTTPException(503, "Search is busy. Try again in a moment.")
    try:
        results = engine.run(data.question, data.method, data.limit, compare)
    finally:
        engine.lock.release()
    tasks.add_task(count, data.method)
    return results


@app.post("/search")
def search(data: Request, tasks: BackgroundTasks):
    return retrieve(data, tasks)


@app.post("/ask")
def ask(data: Request, tasks: BackgroundTasks):
    r = retrieve(data, tasks)
    return {**r, **answer(data.question, r["documents"])}


@app.post("/compare")
def compare(data: Request, tasks: BackgroundTasks):
    return retrieve(data, tasks, True)


configure(app)
