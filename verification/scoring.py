"""Evidence Scoring and Verification Confidence Score (VCS) Engine (Milestone 8).

Calculates claim-level confidence and multi-signal VCS combining retrieval quality,
claim-level grounding confidence (coverage, support type, relevance), cross-modal
consistency, and non-duplicated contradiction penalties.
"""

import logging
from typing import Any, Dict, List, Optional
from ingestion.schemas import CanonicalEvidence
from verification.base import (
    ClaimVerificationResult,
    CrossModalConflict,
    SupportType,
    VerificationStatus,
)

logger = logging.getLogger(__name__)

_SUPPORT_QUALITY_WEIGHTS: Dict[SupportType, float] = {
    SupportType.DIRECT_TEXT: 1.00,
    SupportType.DIRECT_VISUAL: 1.00,
    SupportType.CROSS_MODAL: 1.00,
    SupportType.INFERRED: 0.72,
    SupportType.NONE: 0.72,
}


def normalize_retrieval_scores(
    evidence: List[CanonicalEvidence],
    retrieval_scores: Optional[List[float]] = None,
) -> tuple[float, Dict[str, float]]:
    """Normalize retrieval scores into [0, 1] and build per-evidence score lookup."""
    score_map: Dict[str, float] = {}

    if retrieval_scores and len(retrieval_scores) > 0:
        valid_scores: List[float] = []
        for idx, raw_s in enumerate(retrieval_scores):
            if raw_s is None:
                continue
            val = float(raw_s)
            norm = min(1.0, val * 40.0) if (0.0 < val < 0.1) else max(0.0, min(1.0, val))
            valid_scores.append(norm)
            if idx < len(evidence):
                score_map[evidence[idx].evidence_id] = norm
        avg_retrieval = (sum(valid_scores) / len(valid_scores)) if valid_scores else 0.0
        return avg_retrieval, score_map

    if evidence:
        avg_retrieval = min(1.0, len(evidence) / 5.0)
        for ev in evidence:
            score_map[ev.evidence_id] = 0.75
        return avg_retrieval, score_map

    return 0.0, score_map


def compute_claim_confidence(
    status: VerificationStatus,
    coverage: float,
    support_type: SupportType = SupportType.NONE,
    supporting_evidence: Optional[List[str]] = None,
    contradicting_evidence: Optional[List[str]] = None,
    evidence_score_map: Optional[Dict[str, float]] = None,
    default_relevance: float = 0.75,
    is_legacy_stub: bool = False,
) -> float:
    """Compute verification confidence in [0, 1] for a single atomic claim."""
    if status in (VerificationStatus.CONTRADICTED, VerificationStatus.UNSUPPORTED):
        return 0.0

    cov = min(1.0, max(0.0, float(coverage)))
    if status == VerificationStatus.INSUFFICIENT:
        return round(min(0.45, 0.35 * cov), 4)

    supp_ids = supporting_evidence or []
    effective_cov = 0.80 if (is_legacy_stub and cov == 0.0 and not supp_ids) else cov

    if is_legacy_stub and support_type == SupportType.NONE:
        support_quality = 0.90
    elif support_type == SupportType.NONE and supp_ids:
        support_quality = 0.92
    else:
        support_quality = _SUPPORT_QUALITY_WEIGHTS.get(support_type, 0.72)

    if supp_ids and evidence_score_map:
        matched_scores = [evidence_score_map[eid] for eid in supp_ids if eid in evidence_score_map]
        relevance_signal = max(matched_scores) if matched_scores else default_relevance
    else:
        relevance_signal = default_relevance
    relevance_signal = min(1.0, max(0.0, float(relevance_signal)))

    if is_legacy_stub and not supp_ids:
        grounding_strength = 0.80
    elif support_type == SupportType.INFERRED or not supp_ids:
        grounding_strength = 0.70
    elif len(supp_ids) >= 2 or (len(supp_ids) == 1 and effective_cov >= 0.80):
        grounding_strength = 1.00
    else:
        grounding_strength = 0.85

    conf = support_quality * (
        0.45 * effective_cov + 0.30 * relevance_signal + 0.25 * grounding_strength
    )
    if contradicting_evidence:
        conf = max(0.0, conf - 0.30)

    return round(min(1.0, max(0.0, conf)), 4)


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
        """Compute composite VCS in [0, 1] by normalizing positive verification weights and deducting contradiction penalties."""
        avg_retrieval, score_map = normalize_retrieval_scores(evidence, retrieval_scores)

        n_total = len(claim_results)
        claim_confidences: List[Dict[str, Any]] = []
        support_type_counts: Dict[str, int] = {}

        if n_total > 0:
            n_supported = sum(1 for c in claim_results if c.status == VerificationStatus.SUPPORTED)
            n_contradicted = sum(1 for c in claim_results if c.status == VerificationStatus.CONTRADICTED)
            supported_ratio = n_supported / n_total
            contradicted_ratio = n_contradicted / n_total

            per_claim_vals: List[float] = []
            coverages: List[float] = []
            default_rel = avg_retrieval if retrieval_scores else 0.75

            for c in claim_results:
                is_stub = (
                    c.status == VerificationStatus.SUPPORTED
                    and c.confidence == 0.0
                    and c.coverage == 0.0
                    and not c.supporting_evidence
                    and c.rationale is None
                    and c.support_type == SupportType.NONE
                )
                if c.confidence > 0.0 and not (c.supporting_evidence and score_map):
                    c_conf = min(1.0, max(0.0, float(c.confidence)))
                else:
                    c_conf = compute_claim_confidence(
                        status=c.status,
                        coverage=c.coverage,
                        support_type=c.support_type,
                        supporting_evidence=c.supporting_evidence,
                        contradicting_evidence=c.contradicting_evidence,
                        evidence_score_map=score_map,
                        default_relevance=default_rel,
                        is_legacy_stub=is_stub,
                    )

                per_claim_vals.append(c_conf)
                coverages.append(c.coverage)
                st_key = c.support_type.value if hasattr(c.support_type, "value") else str(c.support_type)
                support_type_counts[st_key] = support_type_counts.get(st_key, 0) + 1
                claim_confidences.append({
                    "claim_id": c.claim_id,
                    "status": c.status.value if hasattr(c.status, "value") else str(c.status),
                    "support_type": st_key,
                    "coverage": round(c.coverage, 3),
                    "confidence": c_conf,
                })

            mean_claim_conf = sum(per_claim_vals) / n_total
            mean_coverage = sum(coverages) / n_total
        else:
            supported_ratio = 0.5 if evidence else 0.0
            contradicted_ratio = 0.0
            mean_claim_conf = 0.5 if evidence else 0.0
            mean_coverage = 0.0

        consistency = max(0.0, 1.0 - (len(conflicts) * 0.5))

        # Normalize positive signal weights so an answer with zero contradictions and full grounding
        # can reach the full [0, 1] confidence scale instead of hitting an artificial 0.70 ceiling.
        pos_sum = max(self.w1 + self.w2 + self.w4, 1e-6)
        nw1 = self.w1 / pos_sum
        nw2 = self.w2 / pos_sum
        nw4 = self.w4 / pos_sum

        positive_vcs = (
            (nw1 * avg_retrieval)
            + (nw2 * mean_claim_conf)
            + (nw4 * consistency)
        )

        # Apply a single bounded contradiction/conflict penalty without double-penalizing
        conflict_severity = min(1.0, len(conflicts) * 0.5)
        contradiction_penalty = self.w3 * max(contradicted_ratio, conflict_severity)

        raw_vcs = positive_vcs - contradiction_penalty
        final_vcs = round(max(0.0, min(1.0, raw_vcs)), 4)

        breakdown = {
            "vcs_score": final_vcs,
            "avg_retrieval_score": round(avg_retrieval, 4),
            "mean_claim_confidence": round(mean_claim_conf, 4),
            "mean_coverage": round(mean_coverage, 4),
            "supported_ratio": round(supported_ratio, 4),
            "contradicted_ratio": round(contradicted_ratio, 4),
            "consistency_score": round(consistency, 4),
            "contradiction_penalty": round(contradiction_penalty, 4),
            "num_claims": n_total,
            "num_conflicts": len(conflicts),
            "num_evidence_items": len(evidence),
            "support_type_counts": support_type_counts,
            "claim_confidences": claim_confidences,
            "weights": {
                "w1_retrieval": self.w1,
                "w2_supported": self.w2,
                "w3_contradicted": self.w3,
                "w4_consistency": self.w4,
                "normalized_positive": {
                    "retrieval": round(nw1, 4),
                    "claim_confidence": round(nw2, 4),
                    "consistency": round(nw4, 4),
                },
            },
        }

        return final_vcs, breakdown
