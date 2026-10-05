"""Tests for Grounded VLM Generation (Milestone 4)."""

from generation.vlm import GroundedVisionLanguageModel
from ingestion.schemas import CanonicalEvidence, ModalityType


def test_vlm_grounded_answer():
    vlm = GroundedVisionLanguageModel()
    evidence = [
        CanonicalEvidence(
            evidence_id="doc1_p4_txt_1",
            document_id="doc1",
            page=4,
            modality=ModalityType.TEXT,
            content="Our FY2024 revenue reached $64 million, driven by software subscriptions.",
        ),
        CanonicalEvidence(
            evidence_id="doc1_p12_tbl_1",
            document_id="doc1",
            page=12,
            modality=ModalityType.TABLE,
            content="| Segment | Revenue |\n| Enterprise | $224M |",
        ),
    ]

    candidate = vlm.generate_candidate_answer("What was the FY2024 revenue?", evidence)
    assert candidate.answer_id is not None
    assert len(candidate.answer_text) > 0
    assert "doc1_p4_txt_1" in candidate.evidence_used
    assert len(candidate.claims) > 0


def test_vlm_empty_evidence():
    vlm = GroundedVisionLanguageModel()
    candidate = vlm.generate_candidate_answer("What is the Q1 revenue?", [])
    assert "Insufficient evidence" in candidate.answer_text
    assert len(candidate.evidence_used) == 0
