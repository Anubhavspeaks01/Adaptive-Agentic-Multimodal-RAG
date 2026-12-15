"""Integration tests for FastAPI endpoints (Milestones 1-8)."""

from fastapi.testclient import TestClient
from backend.api.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert any("Milestone 1" in m for m in data["milestones_active"])
    assert any("Milestone 8" in m for m in data["milestones_active"])
    assert data["models"]["embedding"] == "BAAI/bge-m3"
    assert data["models"]["vlm"] == "gemini-3.5-flash-lite"
    assert "vector_index" in data


def test_documents_crud_endpoints():
    response = client.get("/api/documents")
    assert response.status_code == 200
    data = response.json()
    assert "documents" in data


def test_plan_endpoint():
    response = client.post("/plan", json={"query": "Compare Table 4 on page 8 with Figure 3."})
    assert response.status_code == 200
    data = response.json()
    assert "plan" in data
    assert data["plan"]["reasoning_intent"] == "cross_modal_comparison"
    assert 8 in data["plan"]["target_pages"]


def test_verify_endpoint():
    response = client.post(
        "/verify",
        json={
            "claims": [
                {
                    "claim_id": "c1",
                    "claim_text": "Enterprise revenue reached $224M.",
                    "target_modality": "text",
                }
            ],
            "evidence": [
                {
                    "evidence_id": "ev1",
                    "document_id": "doc1",
                    "page": 1,
                    "modality": "text",
                    "content": "Enterprise revenue reached $224M in FY24.",
                }
            ],
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "results" in data
    assert len(data["results"]) == 1
    assert data["results"][0]["status"] == "SUPPORTED"
    assert "vcs_score" in data


def test_retrieve_endpoint():
    response = client.post(
        "/retrieve",
        json={
            "query": "financial revenue and performance",
            "top_k": 3,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "results" in data
    assert "total_results" in data


def test_ask_endpoint(monkeypatch):
    from backend.api.main import agent_service
    from generation.llm_client import MultimodalLLMClient
    monkeypatch.setattr(agent_service.agent, "llm_client", MultimodalLLMClient(api_key=""))
    monkeypatch.setattr(agent_service.agent.vlm, "llm_client", MultimodalLLMClient(api_key=""))
    monkeypatch.setattr(agent_service.agent.planner, "llm_client", MultimodalLLMClient(api_key=""))
    monkeypatch.setattr(agent_service.agent.grader, "llm_client", MultimodalLLMClient(api_key=""))
    monkeypatch.setattr(agent_service.agent.verifier, "llm_client", MultimodalLLMClient(api_key=""))
    monkeypatch.setattr(agent_service.agent.conflict_detector, "llm_client", MultimodalLLMClient(api_key=""))
    monkeypatch.setattr(agent_service.agent.diagnostician, "llm_client", MultimodalLLMClient(api_key=""))
    response = client.post(
        "/ask",
        json={
            "query": "What was the reported revenue in the document?",
            "baseline_mode": "proposed",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "query" in data
    assert "answer" in data
    assert "status" in data
    assert "confidence" in data
    assert "metadata" in data


def test_benchmark_endpoint(monkeypatch):
    from backend.api.main import agent_service
    from benchmarks.run_evals import BenchmarkEvaluator
    monkeypatch.setattr(agent_service, "evaluator", BenchmarkEvaluator(offline=True))
    response = client.get("/benchmark")
    assert response.status_code == 200
    data = response.json()
    assert "baselines" in data
    assert "B4: Proposed Agentic RAG" in data["baselines"]
