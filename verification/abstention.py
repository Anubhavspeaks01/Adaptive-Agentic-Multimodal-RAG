"""Selective Abstention Engine (Milestone 8).

Implements calibrated threshold rules:
- VCS >= 0.80: High confidence verified generation.
- 0.50 <= VCS < 0.80: Generation with warning annotations.
- VCS < 0.50: Selective abstention with structured refusal and gap analysis.
"""

import logging
from typing import Any, Dict, List, Optional
from generation.base import AtomicClaim, CandidateAnswer
from ingestion.schemas import CanonicalEvidence
from verification.base import ClaimVerificationResult, CrossModalConflict, VerificationStatus

logger = logging.getLogger(__name__)


class SelectiveAbstentionEngine:
    """Evaluates VCS against calibrated thresholds to trigger selective refusal or annotated warnings."""

    def __init__(self, critical_threshold: float = 0.80, low_threshold: float = 0.50):
        self.critical_threshold = critical_threshold
        self.low_threshold = low_threshold

    def evaluate(
        self,
        vcs_score: float,
        candidate_answer: Optional[CandidateAnswer],
        claims: List[AtomicClaim],
        claim_results: List[ClaimVerificationResult],
        conflicts: List[CrossModalConflict],
        evidence: List[CanonicalEvidence],
    ) -> Dict[str, Any]:
        """Produce final answer payload or structured abstention refusal."""
        supported_claims = [c for c in claim_results if c.status == VerificationStatus.SUPPORTED]
        contradicted_claims = [c for c in claim_results if c.status == VerificationStatus.CONTRADICTED]
        unsupported_claims = [c for c in claim_results if c.status == VerificationStatus.UNSUPPORTED]
        insufficient_claims = [c for c in claim_results if c.status == VerificationStatus.INSUFFICIENT]

        base_text = candidate_answer.answer_text if candidate_answer else "Verified atomic assertions."
        lower_base = base_text.lower()
        first_sentence = lower_base.split(".")[0] if "." in lower_base else lower_base
        explicit_refusal_phrases = (
            "does not contain",
            "does not provide",
            "does not mention",
            "does not discuss",
            "do not contain",
            "do not mention",
            "insufficient evidence",
            "cannot be answered",
            "cannot determine",
            "cannot find",
            "unable to answer",
            "not mentioned in the provided",
            "not found in the provided",
            "no mention of",
            "no information in the provided",
            "no information about",
            "missing from the provided",
            "not available in the provided",
            "not specified in the provided",
        )
        candidate_declined = (
            candidate_answer is not None
            and not conflicts
            and (
                any(p in first_sentence for p in explicit_refusal_phrases)
                or (any(p in lower_base for p in explicit_refusal_phrases) and not supported_claims)
            )
        )

        # Case 0: Explicit unanswerable / refusal detected by generator + zero supported claims
        if candidate_declined:
            return {
                "abstained": True,
                "confidence_level": "LOW_ABSTAINED",
                "final_text": base_text,
                "status": VerificationStatus.INSUFFICIENT,
                "abstention_reason": "Retrieved evidence does not contain information required to answer the query.",
                "warnings": ["Abstained: insufficient evidence in document."],
            }

        # Case 1: High confidence passing
        if vcs_score >= self.critical_threshold and not contradicted_claims and not conflicts:
            return {
                "abstained": False,
                "confidence_level": "HIGH",
                "final_text": base_text,
                "status": VerificationStatus.SUPPORTED,
                "abstention_reason": None,
                "warnings": [],
            }

        # Case 2: Moderate confidence passing (with warnings for unverified claims)
        if vcs_score >= self.low_threshold and not contradicted_claims and not conflicts:
            warnings = []
            for uc in unsupported_claims + insufficient_claims:
                warnings.append(f"Claim [{uc.claim_id}] could not be fully verified against document evidence.")

            annotated_text = base_text
            if warnings:
                annotated_text += "\n\n⚠️ **Verification Note:** Some aspects have partial evidence or footnotes in the document."

            return {
                "abstained": False,
                "confidence_level": "MODERATE",
                "final_text": annotated_text,
                "status": VerificationStatus.INSUFFICIENT if insufficient_claims else VerificationStatus.SUPPORTED,
                "abstention_reason": None,
                "warnings": warnings,
            }

        # Case 3: Partial support (supported claims outnumber contradicted claims and no severe cross-modal conflict)
        if supported_claims and evidence and len(supported_claims) > len(contradicted_claims) and not conflicts:
            warnings = [f"Claim [{uc.claim_id}] could not be fully verified." for uc in unsupported_claims + insufficient_claims + contradicted_claims]
            annotated_text = base_text + "\n\n⚠️ **Verification Note:** Answer based on supported document evidence. Certain details could not be independently corroborated."
            return {
                "abstained": False,
                "confidence_level": "MODERATE_PARTIAL",
                "final_text": annotated_text,
                "status": VerificationStatus.SUPPORTED if len(supported_claims) >= len(unsupported_claims) else VerificationStatus.INSUFFICIENT,
                "abstention_reason": None,
                "warnings": warnings,
            }

        # Case 4: Explicit contradiction or completely missing evidence -> Selective Abstention
        refusal_lines = [
            "⚠️ **Selective Abstention:** I am unable to answer this question with sufficient confidence based on the provided document.",
        ]

        if contradicted_claims:
            refusal_lines.append("\n**Reason for Refusal:** Direct factual contradictions were detected during cross-modal verification:")
            for cc in contradicted_claims:
                refusal_lines.append(f"- Claim `{cc.claim_id}`: {cc.rationale}")

        if conflicts:
            refusal_lines.append("\n**Cross-Modal Discrepancies:**")
            for c in conflicts:
                refusal_lines.append(f"- {c.description} (Suggested: {c.suggested_action})")

        if not evidence or len(evidence) == 0:
            refusal_lines.append("\n**Missing Evidence:** No relevant text, tables, or visual charts were retrieved for this inquiry.")
        elif insufficient_claims and not supported_claims:
            refusal_lines.append("\n**Missing Evidence Scope:** Key parameters, footnotes, or appendix records required to substantiate claims were not found.")

        abstention_text = "\n".join(refusal_lines)

        return {
            "abstained": True,
            "confidence_level": "LOW_ABSTAINED",
            "final_text": abstention_text,
            "status": VerificationStatus.CONTRADICTED if contradicted_claims else VerificationStatus.INSUFFICIENT,
            "abstention_reason": f"VCS score ({vcs_score:.2f}) below critical threshold ({self.low_threshold:.2f})." if not contradicted_claims else "Cross-modal contradictions detected.",
            "warnings": [f"Abstained due to {'contradictions' if contradicted_claims else f'low confidence ({vcs_score:.2f})'}"],
        }
