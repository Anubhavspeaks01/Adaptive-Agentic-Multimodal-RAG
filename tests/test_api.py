"""Integration tests for FastAPI endpoints."""

from fastapi.testclient import TestClient
from backend.api.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["models"]["embedding"] == "BAAI/bge-m3"
    assert data["models"]["vlm"] == "Qwen3-VL-8B-Instruct"


def test_documents_and_evidence_endpoints():
    response = client.get("/documents")
    assert response.status_code == 200
    docs = response.json()["documents"]
    assert len(docs) >= 1

    doc_id = docs[0]["document_id"]
    detail_res = client.get(f"/documents/{doc_id}")
    assert detail_res.status_code == 200
    doc_data = detail_res.json()
    assert len(doc_data["evidence_items"]) > 0

    first_ev_id = doc_data["evidence_items"][0]["evidence_id"]
    ev_res = client.get(f"/evidence/{first_ev_id}")
    assert ev_res.status_code == 200
    assert ev_res.json()["evidence_id"] == first_ev_id


def test_ask_endpoint_scaffold():
    response = client.post("/ask", json={"query": "What is the revenue?"})
    assert response.status_code == 200
    data = response.json()
    assert data["abstained"] is True
    assert data["status"] == "INSUFFICIENT"
