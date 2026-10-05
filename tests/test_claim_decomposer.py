"""Tests for Atomic Claim Decomposition and Attribution (Milestone 5)."""

from generation.base import CandidateAnswer
from ingestion.schemas import ModalityType
from verification.decomposer import AtomicClaimDecomposer


def test_atomic_claim_decomposer():
    decomposer = AtomicClaimDecomposer()

    candidate = CandidateAnswer(
        answer_id="ans_test",
        query="What is the revenue?",
        answer_text=(
            "According to the text on Page 4, Q4 software revenue was $85 million [doc1_p4_txt]. "
            "The table on Page 12 records: Operating Profit $72M [doc1_p12_tbl]. "
            "Furthermore, Figure on Page 6 demonstrates the visual data trend [doc1_p6_fig]."
        ),
        evidence_used=["doc1_p4_txt", "doc1_p12_tbl", "doc1_p6_fig"],
    )

    claims = decomposer.decompose(candidate)
    assert len(claims) >= 3

    # Check modalities
    modalities = [c.target_modality for c in claims]
    assert ModalityType.TEXT in modalities or ModalityType.TABLE in modalities
    assert any(c.primary_source_ref for c in claims)
