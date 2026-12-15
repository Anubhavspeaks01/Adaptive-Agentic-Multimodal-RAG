"""Tests for LangGraph Agentic Re-retrieval and State Machine (Milestone 7)."""

from agent.diagnostician import FailureDiagnostician
from agent.graph import MultimodalAgent
from backend.services.retrieval_service import get_retrieval_service
from generation.llm_client import MultimodalLLMClient
from ingestion.schemas import ModalityType
from verification.base import ClaimVerificationResult, CrossModalConflict, VerificationStatus


def test_failure_diagnostician():
    diagnostician = FailureDiagnostician(llm_client=MultimodalLLMClient(api_key=""))
    failures = [
        ClaimVerificationResult(
            claim_id="c1",
            status=VerificationStatus.CONTRADICTED,
            rationale="Numerical mismatch between text and chart.",
        )
    ]
    conflicts = [
        CrossModalConflict(
            conflict_id="conf_1",
            modality_a=ModalityType.TEXT,
            evidence_id_a="ev1",
            modality_b=ModalityType.CAPTION,
            evidence_id_b="ev2",
            description="FY24 revenue discrepancy between text $64M and chart $41M.",
        )
    ]

    action = diagnostician.diagnose(failures, conflicts, "What was the FY2024 revenue?", iteration=1)
    assert action is not None
    assert action.iteration == 1
    assert "constant currency" in action.expanded_query or "fiscal year" in action.expanded_query


def test_multimodal_agent_graph_execution():
    retrieval_service = get_retrieval_service()
    agent = MultimodalAgent(
        retrieval_service=retrieval_service,
        max_iterations=2,
        llm_client=MultimodalLLMClient(api_key=""),
    )

    state = agent.run("What is the revenue in the document?")
    assert "final_answer" in state
    assert state.get("iteration") >= 1
    assert "vcs_score" in state
    assert state.get("vcs_score") >= 0.0
