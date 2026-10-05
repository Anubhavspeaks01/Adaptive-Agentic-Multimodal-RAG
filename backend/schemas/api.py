"""API Request and Response Pydantic Schemas."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from agent.base import QueryPlan
from generation.base import AtomicClaim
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


class RetrieveRequest(BaseModel):
    """Multimodal vector retrieval request."""
    query: str
    document_id: Optional[str] = None
    modalities: Optional[List[str]] = Field(
        default=None,
        description="Filter modalities: ['text', 'table', 'image', 'caption']",
    )
    target_pages: Optional[List[int]] = None
    top_k: int = Field(default=5, ge=1, le=50)


class SearchResultItem(BaseModel):
    """Individual retrieved multimodal evidence hit."""
    evidence: CanonicalEvidence
    score: float
    rank: int
    modality: str


class RetrieveResponse(BaseModel):
    """Response containing ranked multimodal evidence items."""
    query: str
    document_id: Optional[str] = None
    total_results: int
    results: List[SearchResultItem]


class IndexDocumentResponse(BaseModel):
    """Result of indexing a document into vector store."""
    document_id: str
    indexed_counts: Dict[str, int]
    total_indexed: int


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


class PlanQueryRequest(BaseModel):
    """Query planning request."""
    query: str


class PlanQueryResponse(BaseModel):
    """Structured query plan response."""
    plan: QueryPlan


class VerifyClaimsRequest(BaseModel):
    """Request to verify claims against evidence pool."""
    claims: List[AtomicClaim]
    evidence: List[CanonicalEvidence]


class VerifyClaimsResponse(BaseModel):
    """Result of verifying claims and checking cross-modal conflicts."""
    results: List[ClaimVerificationResult]
    conflicts: List[CrossModalConflict]
    vcs_score: float
    abstained: bool


class BenchmarkResponse(BaseModel):
    """Live benchmark evaluation metrics across baselines."""
    baselines: Dict[str, Any]
