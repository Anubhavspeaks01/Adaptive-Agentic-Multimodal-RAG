"""Abstract interfaces and schemas for Verification, Conflict Detection, and Confidence Scoring.

Implements the formal verification states and cross-modal conflict representations.
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field
from generation.base import AtomicClaim
from ingestion.schemas import CanonicalEvidence, ModalityType


class VerificationStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    UNSUPPORTED = "UNSUPPORTED"
    INSUFFICIENT = "INSUFFICIENT"


class SupportType(str, Enum):
    DIRECT_TEXT = "direct_text"
    DIRECT_VISUAL = "direct_visual"
    CROSS_MODAL = "cross_modal"
    INFERRED = "inferred"
    NONE = "none"


class ClaimVerificationResult(BaseModel):
    """Fine-grained verification outcome for a single atomic claim."""
    claim_id: str
    status: VerificationStatus
    supporting_evidence: List[str] = Field(default_factory=list, description="IDs of supporting evidence units")
    contradicting_evidence: List[str] = Field(default_factory=list, description="IDs of contradicting evidence units")
    coverage: float = Field(default=0.0, ge=0.0, le=1.0, description="Fraction of required parameters found")
    support_type: SupportType = Field(
        default=SupportType.NONE,
        description="Grounding mode: direct_text, direct_visual, cross_modal, inferred, or none",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Claim-level verification confidence combining status, support type, coverage, and evidence quality",
    )
    rationale: Optional[str] = Field(default=None, description="Internal reasoning trace")


class CrossModalConflict(BaseModel):
    """Detailed record of a factual contradiction between two modalities."""
    conflict_id: str
    claim_id: Optional[str] = None
    modality_a: ModalityType
    evidence_id_a: str
    modality_b: ModalityType
    evidence_id_b: str
    description: str
    suggested_action: Optional[str] = None


class VerificationDecision(BaseModel):
    """Aggregated verification verdict for the entire candidate answer."""
    overall_status: VerificationStatus
    confidence_score: float = Field(ge=0.0, le=1.0)
    claim_results: List[ClaimVerificationResult] = Field(default_factory=list)
    detected_conflicts: List[CrossModalConflict] = Field(default_factory=list)
    should_abstain: bool = False
    abstention_reason: Optional[str] = None


class Verifier(ABC):
    """Abstract interface for claim verification engine."""

    @abstractmethod
    def verify_claims(
        self,
        claims: List[AtomicClaim],
        evidence: List[CanonicalEvidence],
    ) -> List[ClaimVerificationResult]:
        """Verify each atomic claim against retrieved multimodal evidence."""
        pass


class ConflictDetector(ABC):
    """Abstract interface for cross-modal conflict detection."""

    @abstractmethod
    def detect_conflicts(
        self,
        evidence: List[CanonicalEvidence],
        claims: Optional[List[AtomicClaim]] = None,
    ) -> List[CrossModalConflict]:
        """Detect disagreements across text, tables, figures, captions, or pages."""
        pass
