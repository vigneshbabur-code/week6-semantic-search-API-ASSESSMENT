from fastapi.testclient import TestClient
from src.api import API_KEY, app

HEADERS = {"x-api-key": API_KEY}


def test_health_endpoint():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


def test_search_requires_api_key():
    with TestClient(app) as client:
        r = client.post("/search", json={"query": "leave policy", "top_k": 3})
        assert r.status_code == 422


def test_search_rejects_invalid_top_k():
    with TestClient(app) as client:
        r = client.post("/search", headers=HEADERS, json={"query": "leave policy", "top_k": 50})
        assert r.status_code == 422


def test_upload_document_and_search():
    with TestClient(app) as client:
        up = client.post(
            "/documents?doc_type=TXT",
            headers=HEADERS,
            files={"file": ("policy.txt", b"Annual leave policy grants 18 days paid time off.", "text/plain")},
        )
        assert up.status_code == 200
        assert up.json()["indexed_chunks"] >= 1

        sr = client.post("/search", headers=HEADERS, json={"query": "annual leave", "top_k": 3})
        assert sr.status_code == 200
        assert len(sr.json()["results"]) >= 1


def test_search_doc_type_filter():
    with TestClient(app) as client:
        sr = client.post(
            "/search",
            headers=HEADERS,
            json={"query": "leave", "top_k": 5, "doc_type": "TXT"},
        )
        assert sr.status_code == 200
        for item in sr.json()["results"]:
            assert item["doc_type"] == "TXT"


def test_search_min_score_threshold():
    with TestClient(app) as client:
        sr = client.post(
            "/search",
            headers=HEADERS,
            json={"query": "completely unrelated xyzzy query", "top_k": 3, "min_score": 0.99},
        )
        assert sr.status_code == 200
        assert sr.json()["results"] == []