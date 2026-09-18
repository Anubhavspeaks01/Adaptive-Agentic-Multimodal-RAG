"""API Request and Response Pydantic Schemas."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from ingestion.schemas import CanonicalEvidence
from verification.base import ClaimVerificationResult, CrossModalConflict, VerificationStatus


class IngestionSummaryResponse(BaseModel):
    """Response returned upon successful PDF ingestion."""
    document_id: str
    filename: str
    num_pages: int
    num_text_blocks: int
    num_tables: int
    num_figures: int
    num_evidence_items: int
    is_scanned: bool
    ingestion_timestamp: str


class DocumentListResponse(BaseModel):
    """List of ingested documents."""
    documents: List[IngestionSummaryResponse]


class AskQueryRequest(BaseModel):
    """User question submission."""
    query: str
    document_id: Optional[str] = None
    baseline_mode: Optional[str] = Field(
        default="proposed",
        description="Mode: 'vlm_only', 'text_rag', 'standard_mm_rag', 'proposed'",
    )


class AskQueryResponse(BaseModel):
    """Comprehensive grounded answer response."""
    query: str
    answer: str
    status: VerificationStatus
    confidence: float
    claims: List[ClaimVerificationResult] = Field(default_factory=list)
    evidence: List[CanonicalEvidence] = Field(default_factory=list)
    detected_conflicts: List[CrossModalConflict] = Field(default_factory=list)
    iterations_used: int = 1
    abstained: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)
