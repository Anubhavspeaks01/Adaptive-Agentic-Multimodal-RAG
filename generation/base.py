"""Abstract interfaces for Vision-Language Models (VLM) and Generation.

Defines the contract for candidate answer drafting and atomic claim extraction.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional
from pydantic import BaseModel, Field
from ingestion.schemas import CanonicalEvidence, ModalityType


class AtomicClaim(BaseModel):
    """An independently verifiable factual assertion decomposed from an answer."""
    claim_id: str
    claim_text: str
    answer_id: Optional[str] = None
    target_modality: Optional[ModalityType] = None
    primary_source_ref: Optional[str] = None


class CandidateAnswer(BaseModel):
    """A draft candidate answer prior to claim-level verification."""
    answer_id: str
    query: str
    answer_text: str
    claims: List[AtomicClaim] = Field(default_factory=list)
    evidence_used: List[str] = Field(default_factory=list, description="IDs of evidence chunks referenced")
    token_usage: Dict[str, int] = Field(default_factory=dict, description="Prompt/completion/total token counts")


class VisionLanguageModel(ABC):
    """Abstract interface for Vision-Language Models (e.g. Gemini 2.5 Flash, GPT-4o)."""

    @abstractmethod
    def generate_candidate_answer(
        self,
        query: str,
        evidence: List[CanonicalEvidence],
        system_prompt: Optional[str] = None,
    ) -> CandidateAnswer:
        """Generate a draft answer grounded strictly in retrieved evidence."""
        pass

    @abstractmethod
    def decompose_into_atomic_claims(
        self,
        candidate_answer: CandidateAnswer,
    ) -> List[AtomicClaim]:
        """Decompose a candidate answer into atomic, testable claims."""
        pass
