"""Tests for Cross-Modal Evidence Verification and Conflict Detection (Milestone 6)."""

from generation.base import AtomicClaim
from ingestion.schemas import CanonicalEvidence, ModalityType
from verification.base import VerificationStatus
from verification.conflict_detector import CrossModalConflictDetector
from verification.verifier import CrossModalEvidenceVerifier


def test_cross_modal_verifier_supported():
    verifier = CrossModalEvidenceVerifier()
    evidence = [
        CanonicalEvidence(
            evidence_id="ev1",
            document_id="doc1",
            page=12,
            modality=ModalityType.TEXT,
            content="Operating revenue reached $224 million in FY24.",
        )
    ]
    claim = AtomicClaim(
        claim_id="c1",
        claim_text="Operating revenue reached $224 million.",
        target_modality=ModalityType.TEXT,
    )

    results = verifier.verify_claims([claim], evidence)
    assert len(results) == 1
    assert results[0].status == VerificationStatus.SUPPORTED
    assert "ev1" in results[0].supporting_evidence


def test_cross_modal_verifier_contradicted():
    verifier = CrossModalEvidenceVerifier()
    evidence = [
        CanonicalEvidence(
            evidence_id="ev_chart",
            document_id="doc1",
            page=15,
            modality=ModalityType.CAPTION,
            content="Figure 3: FY2024 Revenue was $41M.",
        )
    ]
    claim = AtomicClaim(
        claim_id="c2",
        claim_text="FY2024 Revenue was $64M.",
        target_modality=ModalityType.IMAGE,
    )

    results = verifier.verify_claims([claim], evidence)
    assert len(results) == 1
    assert results[0].status == VerificationStatus.CONTRADICTED


def test_conflict_detector():
    detector = CrossModalConflictDetector()
    evidence = [
        CanonicalEvidence(
            evidence_id="ev_txt",
            document_id="doc1",
            page=4,
            modality=ModalityType.TEXT,
            content="FY2024 revenue reached $64 million.",
        ),
        CanonicalEvidence(
            evidence_id="ev_fig",
            document_id="doc1",
            page=15,
            modality=ModalityType.CAPTION,
            content="Figure 3 shows FY2024 revenue was $41M.",
        ),
    ]

    conflicts = detector.detect_conflicts(evidence)
    assert len(conflicts) >= 1
    assert conflicts[0].modality_a == ModalityType.TEXT
    assert conflicts[0].modality_b == ModalityType.CAPTION
