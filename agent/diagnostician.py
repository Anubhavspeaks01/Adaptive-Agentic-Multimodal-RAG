"""Failure Diagnosis and Query Expansion (Milestone 7).

Analyzes verification failures and cross-modal discrepancies to identify root causes
(e.g., temporal shift, currency basis, unparsed footnotes) and formulates expanded retrieval queries.
"""

import logging
import re
from typing import List, Optional
from agent.base import ReRetrievalAction
from ingestion.schemas import ModalityType
from verification.base import ClaimVerificationResult, CrossModalConflict, VerificationStatus

logger = logging.getLogger(__name__)


class FailureDiagnostician:
    """Diagnoses verification failures and synthesizes expanded query plans."""

    def diagnose(
        self,
        failures: List[ClaimVerificationResult],
        conflicts: List[CrossModalConflict],
        current_query: str,
        iteration: int = 1,
    ) -> Optional[ReRetrievalAction]:
        """Diagnose root cause and return an actionable ReRetrievalAction."""
        if not failures and not conflicts:
            return None

        # Detect primary root cause
        is_temporal_shift = False
        is_currency_mismatch = False
        is_missing_footnote = False

        expanded_terms = []
        target_modalities = set()

        for conflict in conflicts:
            desc = conflict.description.lower()
            if any(k in desc for k in ["fy", "2023", "2024", "quarter", "q3", "q4"]):
                is_temporal_shift = True
                expanded_terms.extend(["fiscal year", "constant currency", "projections", "actuals"])
            if any(k in desc for k in ["usd", "$", "revenue", "currency"]):
                is_currency_mismatch = True
                expanded_terms.extend(["constant currency", "adjusted", "footnotes", "exchange rate"])
            
            target_modalities.add(conflict.modality_a)
            target_modalities.add(conflict.modality_b)

        for fail in failures:
            if fail.status == VerificationStatus.CONTRADICTED:
                expanded_terms.extend(["notes", "definition", "basis of preparation", "reconciliation"])
            elif fail.status == VerificationStatus.INSUFFICIENT:
                is_missing_footnote = True
                expanded_terms.extend(["appendix", "detail", "table footnote", "caption"])

        # Determine diagnostic rationale
        if is_temporal_shift:
            rationale = "Temporal/period shift detected between narrative and visual charts. Expanding query to search adjacent pages and fiscal year definitions."
        elif is_currency_mismatch:
            rationale = "Currency or accounting basis discrepancy detected. Querying for constant currency footnotes."
        elif is_missing_footnote:
            rationale = "Insufficient contextual coverage. Expanding retrieval scope to table footnotes and visual captions."
        else:
            rationale = f"Verification failed with {len(failures)} unverified claims. Expanding query scope."

        # Target modalities
        if not target_modalities:
            target_modalities = {ModalityType.TEXT, ModalityType.TABLE, ModalityType.IMAGE, ModalityType.CAPTION}

        # Build expanded search string
        unique_terms = list(dict.fromkeys(expanded_terms))[:5]
        expanded_query = f"{current_query} {' '.join(unique_terms)}".strip()

        return ReRetrievalAction(
            action_type="diagnostic_expansion",
            expanded_query=expanded_query,
            target_modalities=list(target_modalities),
            target_pages=None,
            rationale=rationale,
            iteration=iteration,
        )
