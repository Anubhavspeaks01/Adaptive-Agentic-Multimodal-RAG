"""Tests for Phase 2 upgrades: CrossEncoderReranker, CRAGRelevanceGrader, LLMClient, and Metrics."""

from benchmarks.metrics_calc import (
    calculate_retrieval_metrics,
    compute_anls,
    compute_exact_match,
    compute_rouge_l,
)
from agent.grader import CRAGRelevanceGrader
from generation.llm_client import MultimodalLLMClient
from ingestion.pdf_parser import _join_lines_dehyphenated
from ingestion.schemas import CanonicalEvidence, ModalityType
from retrieval.reranker import CrossEncoderReranker


def test_dehyphenation():
    lines = ["Many applications in natural language", "processing rely on adapt-", "ing large models."]
    joined = _join_lines_dehyphenated(lines)
    assert "adapting" in joined
    assert "adapt- ing" not in joined


def test_cross_encoder_reranker_heuristic_fallback(monkeypatch):
    monkeypatch.setenv("DISABLE_HF_DOWNLOAD", "1")
    reranker = CrossEncoderReranker(enabled=True)
    ev1 = CanonicalEvidence(
        evidence_id="e1",
        document_id="d1",
        page=1,
        modality=ModalityType.TEXT,
        content="This section discusses weather forecasting in Europe.",
    )
    ev2 = CanonicalEvidence(
        evidence_id="e2",
        document_id="d1",
        page=5,
        modality=ModalityType.TABLE,
        content="Training throughput for LoRA on GPT-3 175B is 43.1 tokens/s.",
    )
    ranked = reranker.rerank(
        query="What is the LoRA training throughput on GPT-3 175B?",
        candidates=[(ev1, 0.7), (ev2, 0.65)],
        top_k=2,
    )
    assert len(ranked) == 2
    assert ranked[0][0].evidence_id == "e2"


def test_crag_relevance_grader_offline(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = MultimodalLLMClient(api_key="", provider="gemini")
    grader = CRAGRelevanceGrader(llm_client=client, relevance_threshold=0.25)

    ev_rel = CanonicalEvidence(
        evidence_id="e_rel",
        document_id="d1",
        page=2,
        modality=ModalityType.TEXT,
        content="LoRA reduces trainable parameters by 10,000 times and GPU memory by 3 times.",
    )
    ev_noise = CanonicalEvidence(
        evidence_id="e_noise",
        document_id="d1",
        page=9,
        modality=ModalityType.TEXT,
        content="References and acknowledgements for workshop reviewers.",
    )
    res = grader.grade(
        query="How much does LoRA reduce trainable parameters and GPU memory?",
        evidence=[ev_rel, ev_noise],
        scores=[0.85, 0.10],
    )
    assert len(res.relevant_evidence) == 1
    assert res.relevant_evidence[0].evidence_id == "e_rel"
    assert res.needs_rewrite is False


def test_benchmark_qa_and_retrieval_metrics():
    assert compute_exact_match("The throughput is 43.1 tokens/s [doc_p5_tbl].", ["43.1 tokens/s"]) == 1.0
    assert compute_anls("43.1 tokens/s", ["43.1 tokens/s"]) == 1.0
    assert compute_rouge_l("LoRA freezes pre-trained weights.", "LoRA freezes pre-trained model weights.") > 0.7
    ret = calculate_retrieval_metrics([["p1", "p5", "p3"], ["p2", "p4"]], [["p5"], ["p1"]], k=5)
    assert ret["recall@5"] == 0.5
    assert ret["mrr"] == 0.25
