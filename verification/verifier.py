"""Cross-Modal Evidence Verification Engine (Milestone 6).

Implements the formal mathematical 4-state verification model:
SUPPORTED, CONTRADICTED, INSUFFICIENT, and UNSUPPORTED.
"""

import logging
import re
from typing import List, Optional, Set, Tuple
from generation.base import AtomicClaim
from ingestion.schemas import CanonicalEvidence, ModalityType
from verification.base import (
    ClaimVerificationResult,
    CrossModalConflict,
    VerificationDecision,
    VerificationStatus,
    Verifier,
)
from verification.conflict_detector import CrossModalConflictDetector

logger = logging.getLogger(__name__)


class CrossModalEvidenceVerifier(Verifier):
    """Evaluates atomic claims against retrieved multimodal evidence using formal state logic."""

    def __init__(self, sufficiency_threshold: float = 0.75):
        self.sufficiency_threshold = sufficiency_threshold
        self.conflict_detector = CrossModalConflictDetector()

    def verify_claims(
        self,
        claims: List[AtomicClaim],
        evidence: List[CanonicalEvidence],
    ) -> List[ClaimVerificationResult]:
        """Verify each atomic claim against raw retrieved multimodal evidence."""
        if not claims:
            return []

        results: List[ClaimVerificationResult] = []

        for claim in claims:
            res = self._verify_single_claim(claim, evidence)
            results.append(res)

        return results

    def _verify_single_claim(
        self,
        claim: AtomicClaim,
        evidence: List[CanonicalEvidence],
    ) -> ClaimVerificationResult:
        """Evaluate a single claim against the evidence pool."""
        if not evidence:
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                status=VerificationStatus.UNSUPPORTED,
                supporting_evidence=[],
                contradicting_evidence=[],
                coverage=0.0,
                rationale="No evidence units provided for verification.",
            )

        supporting_ids: List[str] = []
        contradicting_ids: List[str] = []

        claim_tokens = self._tokenize(claim.claim_text)
        claim_numbers = self._extract_numbers(claim.claim_text)

        best_coverage = 0.0

        for ev in evidence:
            ev_tokens = self._tokenize(ev.content)
            ev_numbers = self._extract_numbers(ev.content)

            # Check overlap / coverage of key terms
            overlap = len(claim_tokens.intersection(ev_tokens))
            coverage = overlap / max(len(claim_tokens), 1)
            if coverage > best_coverage:
                best_coverage = coverage

            # 1. Contradiction check: entity overlaps but numbers disagree
            has_numerical_conflict = False
            # Filter non-trivial numbers (e.g. monetary/percentage values vs years)
            if claim_numbers and ev_numbers and overlap >= 1:
                # If there are numbers in claim that don't match evidence numbers, but evidence has other conflicting numbers
                unmatched_claim_nums = claim_numbers - ev_numbers
                unmatched_ev_nums = ev_numbers - claim_numbers
                if unmatched_claim_nums and unmatched_ev_nums:
                    has_numerical_conflict = True
                    contradicting_ids.append(ev.evidence_id)

            # 2. Entailment / Support check
            if not has_numerical_conflict:
                if claim_numbers:
                    # If claim has numbers, all must be present in the evidence unit
                    if claim_numbers.issubset(ev_numbers) and coverage >= 0.30:
                        supporting_ids.append(ev.evidence_id)
                else:
                    # Pure text claim
                    if coverage >= 0.45:
                        supporting_ids.append(ev.evidence_id)

        # Mathematical state assignment
        if contradicting_ids:
            status = VerificationStatus.CONTRADICTED
            rationale = f"Contradicted by {len(contradicting_ids)} evidence sources reporting conflicting numerical values."
        elif supporting_ids:
            status = VerificationStatus.SUPPORTED
            rationale = f"Supported by {len(supporting_ids)} evidence units ({', '.join(supporting_ids[:3])})."
        elif best_coverage < self.sufficiency_threshold and best_coverage > 0.15:
            status = VerificationStatus.INSUFFICIENT
            rationale = f"Partial context found (coverage: {best_coverage:.2f} < threshold {self.sufficiency_threshold})."
        else:
            status = VerificationStatus.UNSUPPORTED
            rationale = f"No corroborating evidence found in retrieved chunks (coverage: {best_coverage:.2f})."

        return ClaimVerificationResult(
            claim_id=claim.claim_id,
            status=status,
            supporting_evidence=supporting_ids,
            contradicting_evidence=contradicting_ids,
            coverage=round(best_coverage, 3),
            rationale=rationale,
        )

    def _tokenize(self, text: str) -> Set[str]:
        """Extract content words (ignore common stop words)."""
        stopwords = {
            "the", "a", "an", "is", "was", "are", "were", "and", "or", "in", "on", "at",
            "to", "for", "with", "by", "of", "from", "that", "this", "it", "as", "be",
            "shows", "recorded", "based", "according", "page", "table", "figure", "furthermore"
        }
        words = re.findall(r"[a-zA-Z0-9_\-]+", text.lower())
        return {w for w in words if len(w) > 2 and w not in stopwords}

    def _extract_numbers(self, text: str) -> Set[str]:
        """Extract all numeric sequences e.g. 64, 41, 12, 85, 2024."""
        nums = re.findall(r"\d+(?:\.\d+)?", text)
        return set(nums)
