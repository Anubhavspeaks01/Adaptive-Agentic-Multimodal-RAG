"""Abstract interfaces and schemas for Query Planning and Agentic Actions."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional
from pydantic import BaseModel, Field
from ingestion.schemas import ModalityType
from verification.base import ClaimVerificationResult, CrossModalConflict


class QueryPlan(BaseModel):
    """Structured plan compiled from a user question."""
    raw_query: str
    required_modalities: List[ModalityType] = Field(default_factory=list)
    target_entities: List[str] = Field(default_factory=list)
    target_pages: Optional[List[int]] = None
    target_figures: Optional[List[str]] = None
    target_tables: Optional[List[str]] = None
    sub_queries: List[str] = Field(default_factory=list)
    sub_query_modalities: Dict[str, List[ModalityType]] = Field(default_factory=dict)
    reasoning_intent: Optional[str] = None


class ReRetrievalAction(BaseModel):
    """Targeted re-retrieval action triggered by verification or CRAG failures."""
    action_type: str = Field(description="e.g. search_caption, search_adjacent_page, switch_modality")
    expanded_query: str
    target_modalities: List[ModalityType] = Field(default_factory=list)
    target_pages: Optional[List[int]] = None
    target_elements: Optional[List[str]] = None
    rationale: str
    iteration: int = 1


class AgentPlanner(ABC):
    """Abstract interface for query planning and failure diagnosis."""

    @abstractmethod
    def create_plan(self, query: str) -> QueryPlan:
        """Analyze query to identify required modalities and search targets."""
        pass

    @abstractmethod
    def plan_re_retrieval(
        self,
        failures: List[ClaimVerificationResult],
        conflicts: List[CrossModalConflict],
        iteration: int,
    ) -> Optional[ReRetrievalAction]:
        """Diagnose failure and formulate targeted secondary retrieval action."""
        pass
