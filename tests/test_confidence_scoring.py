"""Tests for claim-level confidence, VCS aggregation, and Scenarios A-E."""

from pathlib import Path
from PIL import Image

from agent.graph import MultimodalAgent
from generation.base import AtomicClaim, CandidateAnswer
from generation.llm_client import MultimodalLLMClient
from ingestion.schemas import CanonicalEvidence, ModalityType
from retrieval.embeddings.text_embeddings import FastTextEmbeddingModel
from retrieval.hybrid_retriever import HybridMultimodalRetriever
from retrieval.indexer import MultimodalIndexer
from retrieval.reranker import CrossEncoderReranker
from retrieval.vector_stores.faiss_store import FaissVectorStore
from verification.abstention import SelectiveAbstentionEngine
from verification.base import (
    ClaimVerificationResult,
    CrossModalConflict,
    SupportType,
    VerificationStatus,
)
from verification.conflict_detector import CrossModalConflictDetector
from verification.scoring import EvidenceScorer, compute_claim_confidence
from verification.verifier import CrossModalEvidenceVerifier


class _Adapter:
    def __init__(self, retriever: HybridMultimodalRetriever):
        self.retriever = retriever

    def retrieve(
        self,
        query: str,
        document_id=None,
        modalities=None,
        target_pages=None,
        top_k: int = 5,
        use_bm25: bool = True,
        use_visual: bool = True,
        use_reranker=None,
    ):
        return self.retriever.retrieve(
            query=query,
            top_k=top_k,
            modalities=modalities,
            document_id=document_id,
            target_pages=target_pages,
            use_bm25=use_bm25,
            use_visual=use_visual,
            use_reranker=use_reranker,
        )


def test_claim_confidence_distinguishes_direct_inferred_and_quality():
    score_map = {"ev_high": 0.90, "ev_low": 0.30}

    c_direct = compute_claim_confidence(
        status=VerificationStatus.SUPPORTED,
        coverage=1.0,
        support_type=SupportType.DIRECT_VISUAL,
        supporting_evidence=["ev_high"],
        evidence_score_map=score_map,
    )
    c_inferred = compute_claim_confidence(
        status=VerificationStatus.SUPPORTED,
        coverage=1.0,
        support_type=SupportType.INFERRED,
        supporting_evidence=["ev_high"],
        evidence_score_map=score_map,
    )
    c_weak_rel = compute_claim_confidence(
        status=VerificationStatus.SUPPORTED,
        coverage=1.0,
        support_type=SupportType.DIRECT_TEXT,
        supporting_evidence=["ev_low"],
        evidence_score_map=score_map,
    )
    c_insuff = compute_claim_confidence(
        status=VerificationStatus.INSUFFICIENT,
        coverage=0.5,
    )
    c_unsupp = compute_claim_confidence(
        status=VerificationStatus.UNSUPPORTED,
        coverage=0.0,
    )

    assert 0.85 <= c_direct < 1.0  # Reflects evidence relevance (< 1.0), not artificially 1.0
    assert c_inferred < 0.75 < c_direct
    assert c_weak_rel < c_direct
    assert 0.0 < c_insuff < 0.30
    assert c_unsupp == 0.0


def test_scenario_a_fully_supported_five_claims():
    """Scenario A: 5 atomic claims, all directly supported with coverage=1.00, no contradictions -> >= 0.80."""
    scorer = EvidenceScorer()
    abstention = SelectiveAbstentionEngine(critical_threshold=0.80, low_threshold=0.50)

    ev = CanonicalEvidence(
        evidence_id="doc_p1_fig_01",
        document_id="doc_mri",
        page=1,
        modality=ModalityType.IMAGE,
        content="Fig. 1. (A) T1-weighted, (B) PD-weighted, (C) T2-weighted, and (D) FLAIR images.",
    )
    claims_res = [
        ClaimVerificationResult(
            claim_id=f"claim_{i}",
            status=VerificationStatus.SUPPORTED,
            supporting_evidence=["doc_p1_fig_01"],
            coverage=1.0,
            support_type=SupportType.DIRECT_VISUAL,
        )
        for i in range(1, 6)
    ]

    vcs, breakdown = scorer.calculate_vcs(
        claim_results=claims_res,
        evidence=[ev],
        conflicts=[],
        retrieval_scores=[0.78],
    )
    outcome = abstention.evaluate(
        vcs_score=vcs,
        candidate_answer=CandidateAnswer(answer_id="a1", query="Q", answer_text="T1, PD, T2, FLAIR."),
        claims=[],
        claim_results=claims_res,
        conflicts=[],
        evidence=[ev],
    )

    assert vcs >= 0.80
    assert breakdown["mean_claim_confidence"] >= 0.90
    assert breakdown["contradiction_penalty"] == 0.0
    assert outcome["abstained"] is False
    assert outcome["confidence_level"] == "HIGH"
    assert outcome["status"] == VerificationStatus.SUPPORTED


def test_scenario_b_partially_supported_answer():
    """Scenario B: Mix of supported and insufficient/unsupported claims reduces confidence (< 0.80)."""
    scorer = EvidenceScorer()
    abstention = SelectiveAbstentionEngine(critical_threshold=0.80, low_threshold=0.50)

    ev = CanonicalEvidence(
        evidence_id="ev1",
        document_id="d1",
        page=1,
        modality=ModalityType.TEXT,
        content="Partial context on MRI weighting.",
    )
    claims_res = [
        ClaimVerificationResult(
            claim_id="c1",
            status=VerificationStatus.SUPPORTED,
            supporting_evidence=["ev1"],
            coverage=0.90,
            support_type=SupportType.DIRECT_TEXT,
        ),
        ClaimVerificationResult(
            claim_id="c2",
            status=VerificationStatus.INSUFFICIENT,
            coverage=0.35,
            support_type=SupportType.NONE,
        ),
        ClaimVerificationResult(
            claim_id="c3",
            status=VerificationStatus.UNSUPPORTED,
            coverage=0.10,
            support_type=SupportType.NONE,
        ),
    ]

    vcs, _ = scorer.calculate_vcs(claims_res, [ev], [], retrieval_scores=[0.70])
    outcome = abstention.evaluate(
        vcs_score=vcs,
        candidate_answer=CandidateAnswer(answer_id="a2", query="Q", answer_text="Partial answer."),
        claims=[],
        claim_results=claims_res,
        conflicts=[],
        evidence=[ev],
    )

    assert vcs < 0.80
    assert outcome["confidence_level"] != "HIGH"


def test_scenario_c_unsupported_question_abstains():
    """Scenario C: Question absent from document triggers abstention instead of hallucination."""
    embedder = FastTextEmbeddingModel(dimension=256)
    store = FaissVectorStore(dimension=256)
    ev = CanonicalEvidence(
        evidence_id="ev_mri",
        document_id="doc_mri",
        page=1,
        modality=ModalityType.IMAGE,
        content="Fig. 1. T1-weighted, PD-weighted, T2-weighted, and FLAIR MRI brain scans showing MS lesions.",
    )
    indexer = MultimodalIndexer(vector_store=store, text_embedding_model=embedder)
    indexer.index_evidence_items([ev])
    retriever = HybridMultimodalRetriever(
        vector_store=store,
        text_embedding_model=embedder,
        reranker=CrossEncoderReranker(enabled=False),
    )
    agent = MultimodalAgent(
        retrieval_service=_Adapter(retriever),  # type: ignore[arg-type]
        max_iterations=3,
        llm_client=MultimodalLLMClient(api_key=""),
    )

    state = agent.run("What is the quarterly cloud revenue forecast for 2029?")
    assert state["abstained"] is True
    assert state["iteration"] <= 3


def test_scenario_d_contradictory_evidence_reduces_confidence_and_preserves_loop_cap():
    """Scenario D: Conflicting evidence triggers conflict detection, reduces confidence, and respects max 3 loops."""
    embedder = FastTextEmbeddingModel(dimension=256)
    store = FaissVectorStore(dimension=256)
    ev1 = CanonicalEvidence(
        evidence_id="ev_txt",
        document_id="d_conf",
        page=1,
        modality=ModalityType.TEXT,
        content="FY2024 revenue reached $64 million.",
    )
    ev2 = CanonicalEvidence(
        evidence_id="ev_fig",
        document_id="d_conf",
        page=2,
        modality=ModalityType.CAPTION,
        content="Figure 1: FY2024 revenue was $41 million.",
    )
    indexer = MultimodalIndexer(vector_store=store, text_embedding_model=embedder)
    indexer.index_evidence_items([ev1, ev2])
    retriever = HybridMultimodalRetriever(
        vector_store=store,
        text_embedding_model=embedder,
        reranker=CrossEncoderReranker(enabled=False),
    )
    agent = MultimodalAgent(
        retrieval_service=_Adapter(retriever),  # type: ignore[arg-type]
        max_iterations=3,
        llm_client=MultimodalLLMClient(api_key=""),
    )

    state = agent.run("What was the FY2024 revenue?")
    assert len(state.get("conflicts", [])) >= 1
    assert state["vcs_score"] < 0.80
    assert state["abstained"] is True
    assert state["iteration"] == 3  # Preserves 3-loop maximum


def test_scenario_e_multimodal_figure_verification(tmp_path: Path):
    """Scenario E: Figure-level evidence is verified directly as direct_visual without penalty."""
    img_path = tmp_path / "mri_fig1.png"
    Image.new("RGB", (200, 150), color="gray").save(img_path)

    ev_fig = CanonicalEvidence(
        evidence_id="doc_p1_fig_01",
        document_id="doc_mri",
        page=1,
        modality=ModalityType.IMAGE,
        source_path=str(img_path),
        content=(
            "Fig. 1. (A) T1-weighted, (B) PD-weighted, (C) T2-weighted, and (D) FLAIR images. "
            "Red arrows indicate multiple sclerosis (MS) lesions."
        ),
    )
    claims = [
        AtomicClaim(claim_id="c1", claim_text="Figure 1 shows T1-weighted images.", target_modality=ModalityType.IMAGE, primary_source_ref="doc_p1_fig_01"),
        AtomicClaim(claim_id="c2", claim_text="Figure 1 shows PD-weighted images.", target_modality=ModalityType.IMAGE, primary_source_ref="doc_p1_fig_01"),
        AtomicClaim(claim_id="c3", claim_text="Figure 1 shows T2-weighted images.", target_modality=ModalityType.IMAGE, primary_source_ref="doc_p1_fig_01"),
        AtomicClaim(claim_id="c4", claim_text="Figure 1 shows FLAIR images.", target_modality=ModalityType.IMAGE, primary_source_ref="doc_p1_fig_01"),
        AtomicClaim(claim_id="c5", claim_text="Red arrows indicate multiple sclerosis MS lesions.", target_modality=ModalityType.IMAGE, primary_source_ref="doc_p1_fig_01"),
    ]

    verifier = CrossModalEvidenceVerifier(llm_client=MultimodalLLMClient(api_key=""))
    results = verifier.verify_claims(claims, [ev_fig], retrieval_scores=[0.84])
    assert all(r.status == VerificationStatus.SUPPORTED for r in results)
    assert all(r.support_type == SupportType.DIRECT_VISUAL for r in results)
    assert all(r.confidence >= 0.80 for r in results)

    scorer = EvidenceScorer()
    vcs, breakdown = scorer.calculate_vcs(results, [ev_fig], [], retrieval_scores=[0.84])
    assert vcs >= 0.80
    assert breakdown["support_type_counts"].get("direct_visual") == 5
