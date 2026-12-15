"""Tests for VCS Scoring, Selective Abstention, and Benchmark Suite (Milestone 8)."""

from benchmarks.run_evals import BenchmarkEvaluator
from generation.base import AtomicClaim, CandidateAnswer
from ingestion.schemas import CanonicalEvidence, ModalityType
from verification.abstention import SelectiveAbstentionEngine
from verification.base import ClaimVerificationResult, VerificationStatus
from verification.scoring import EvidenceScorer


def test_evidence_scorer_vcs():
    scorer = EvidenceScorer()
    claim_results = [
        ClaimVerificationResult(claim_id="c1", status=VerificationStatus.SUPPORTED),
        ClaimVerificationResult(claim_id="c2", status=VerificationStatus.SUPPORTED),
    ]
    evidence = [
        CanonicalEvidence(evidence_id="e1", document_id="d1", page=1, modality=ModalityType.TEXT, content="sample content")
    ]
    conflicts = []

    vcs, breakdown = scorer.calculate_vcs(claim_results, evidence, conflicts)
    assert 0.0 <= vcs <= 1.0
    assert vcs >= 0.50
    assert breakdown["supported_ratio"] == 1.0


def test_selective_abstention():
    abstention_engine = SelectiveAbstentionEngine(critical_threshold=0.80, low_threshold=0.50)
    candidate = CandidateAnswer(answer_id="a1", query="Q?", answer_text="Answer text.")
    claims = [AtomicClaim(claim_id="c1", claim_text="Claim.")]
    
    # Contradiction triggers abstention
    claim_results = [ClaimVerificationResult(claim_id="c1", status=VerificationStatus.CONTRADICTED, rationale="Refuted.")]
    eval_res = abstention_engine.evaluate(
        vcs_score=0.30,
        candidate_answer=candidate,
        claims=claims,
        claim_results=claim_results,
        conflicts=[],
        evidence=[],
    )
    assert eval_res["abstained"] is True
    assert "Selective Abstention" in eval_res["final_text"]


def test_benchmark_evaluator():
    evaluator = BenchmarkEvaluator(offline=True)
    results = evaluator.evaluate_all_baselines()
    assert "B1: VLM-Only" in results
    assert "B2: Text-Only RAG" in results
    assert "B3: Standard MM-RAG" in results
    assert "B4: Proposed Agentic RAG" in results
    assert results["B4: Proposed Agentic RAG"]["abstention_f1"] > 0.0
