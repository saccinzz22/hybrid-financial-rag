import pytest
from fastapi.testclient import TestClient
from demo import app
from answers import answer
from utils.fusion import reciprocal_rank_fusion as fuse
from build_live import LIVE


def test_duplicate():
    assert fuse([["x", "x"], ["y"]]) == fuse([["x"], ["y"]])
    with pytest.raises(ValueError):
        fuse([["x"]], [])


def test_fallback(monkeypatch):
    import answers

    monkeypatch.setattr(answers, "permit", lambda: True)

    def bad(*a):
        raise ValueError

    monkeypatch.setattr(answers, "choose", bad)
    d = [{"id": "3", "text": "A bond pays a fixed rate of interest in many cases."}]
    assert answer("bond interest", d)["evidence"][0]["id"] == "3"
    assert not answer("what is the weather?", d)["evidence"]


@pytest.mark.skipif(not (LIVE / "ids.json").exists(), reason="requires the built index")
def test_live():
    with TestClient(app) as c:
        for url in ("health", "model-info", "metrics", "docs"):
            assert c.get("/" + url).is_success
        for method in ("bm25", "dense", "hybrid", "rerank"):
            q = {"question": "What is an emergency fund?", "method": method}
            r = c.post("/ask", json=q).json()
            assert r["count"] == 5
            assert r["evidence"]
            for e in r["evidence"]:
                assert any(
                    d["id"] == e["id"] and e["quote"] in d["text"]
                    for d in r["documents"]
                )
        assert len(c.post("/compare", json=q).json()["comparison"]) == 4
        for invalid in ({}, {"question": "  "}, dict(q, limit=200)):
            assert c.post("/ask", json=invalid).status_code == 422
        assert c.post("/ask", content="a" * 9000).status_code == 413
        for _ in range(31):
            r = c.post("/ask", json={})
        assert r.status_code == 429


def test_grounded_summary(monkeypatch):
    import answers

    docs = [
        {
            "id": "17",
            "text": "An emergency fund covers unexpected expenses such as repairs.",
        }
    ]
    payload = {
        "indices": [0],
        "summary": "An emergency fund covers unexpected expenses.",
    }
    monkeypatch.setattr(answers, "permit", lambda: True)
    monkeypatch.setattr(
        answers, "choose", lambda q, opts: answers.validate(payload, opts)
    )
    result = answer("emergency fund", docs)
    assert result["summary"] == payload["summary"]
    assert result["evidence"] == [{"id": "17", "quote": docs[0]["text"]}]
    for invalid in [[-1], [False], [4], ["17"]]:
        payload["indices"] = invalid
        assert "summary" not in answer("emergency fund", docs)
    payload["indices"] = [0]
    for bad in [
        "An emergency fund covers 99% of expenses.",
        "An emergency fund covers expenses [999].",
        "You should buy an emergency fund.",
        "Unrelated phrases are unsupported.",
    ]:
        payload["summary"] = bad
        assert "summary" not in answer("emergency fund", docs)
