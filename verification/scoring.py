"""Evidence Scoring and Verification Confidence Score (VCS) Engine (Milestone 8).

Calculates multi-signal VCS combining retrieval density, claim support ratio,
contradiction penalty, and cross-modal consistency.
"""

import logging
from typing import Any, Dict, List, Optional
from config.settings import get_settings
from ingestion.schemas import CanonicalEvidence
from verification.base import ClaimVerificationResult, CrossModalConflict, VerificationStatus

logger = logging.getLogger(__name__)


class EvidenceScorer:
    """Calculates the multi-signal Verification Confidence Score (VCS)."""

    def __init__(
        self,
        w1_retrieval: float = 0.20,
        w2_supported: float = 0.40,
        w3_contradicted: float = 0.30,
        w4_consistency: float = 0.10,
    ):
        self.w1 = w1_retrieval
        self.w2 = w2_supported
        self.w3 = w3_contradicted
        self.w4 = w4_consistency

    def calculate_vcs(
        self,
        claim_results: List[ClaimVerificationResult],
        evidence: List[CanonicalEvidence],
        conflicts: List[CrossModalConflict],
        retrieval_scores: Optional[List[float]] = None,
    ) -> tuple[float, Dict[str, Any]]:
        """Compute the composite VCS score and detailed diagnostic breakdown."""
        # 1. Average Retrieval Score
        if retrieval_scores and len(retrieval_scores) > 0:
            avg_retrieval = sum(retrieval_scores) / len(retrieval_scores)
            avg_retrieval = max(0.0, min(1.0, avg_retrieval))
        elif evidence:
            avg_retrieval = min(1.0, len(evidence) / 5.0)
        else:
            avg_retrieval = 0.0

        # 2. Claim support and contradiction ratios
        n_total = len(claim_results)
        if n_total > 0:
            n_supported = sum(1 for c in claim_results if c.status == VerificationStatus.SUPPORTED)
            n_contradicted = sum(1 for c in claim_results if c.status == VerificationStatus.CONTRADICTED)
            supported_ratio = n_supported / n_total
            contradicted_ratio = n_contradicted / n_total
        else:
            # If no claims extracted
            supported_ratio = 0.5 if evidence else 0.0
            contradicted_ratio = 0.0

        # 3. Cross-modal consistency
        # 1.0 if zero conflicts, penalize proportionally by number of conflicts
        consistency = max(0.0, 1.0 - (len(conflicts) * 0.5))

        # 4. Multi-signal formula calculation
        # VCS = w1 * RetrievalScore + w2 * (N_supp / N_tot) - w3 * (N_contra / N_tot) + w4 * Consistency
        raw_vcs = (
            (self.w1 * avg_retrieval)
            + (self.w2 * supported_ratio)
            - (self.w3 * contradicted_ratio)
            + (self.w4 * consistency)
        )

        final_vcs = round(max(0.0, min(1.0, raw_vcs)), 4)

        breakdown = {
            "vcs_score": final_vcs,
            "avg_retrieval_score": round(avg_retrieval, 4),
            "supported_ratio": round(supported_ratio, 4),
            "contradicted_ratio": round(contradicted_ratio, 4),
            "consistency_score": round(consistency, 4),
            "num_claims": n_total,
            "num_conflicts": len(conflicts),
            "num_evidence_items": len(evidence),
            "weights": {
                "w1_retrieval": self.w1,
                "w2_supported": self.w2,
                "w3_contradicted": self.w3,
                "w4_consistency": self.w4,
            },
        }

        return final_vcs, breakdown
