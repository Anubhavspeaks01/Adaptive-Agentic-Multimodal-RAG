"""Cross-Modal Conflict Detector (Milestone 6).

Detects inter-modality contradictions and discrepancies between text chunks,
tabular cell records, and visual figures/captions.
"""

import logging
import re
import uuid
from typing import List, Optional
from generation.base import AtomicClaim
from ingestion.schemas import CanonicalEvidence, ModalityType
from verification.base import ConflictDetector, CrossModalConflict

logger = logging.getLogger(__name__)


class CrossModalConflictDetector(ConflictDetector):
    """Detects factual and numerical disagreements across modalities in retrieved evidence."""

    def detect_conflicts(
        self,
        evidence: List[CanonicalEvidence],
        claims: Optional[List[AtomicClaim]] = None,
    ) -> List[CrossModalConflict]:
        """Examine evidence units for cross-modal discrepancies."""
        conflicts: List[CrossModalConflict] = []

        # Partition evidence by modality
        text_items = [e for e in evidence if e.modality == ModalityType.TEXT]
        table_items = [e for e in evidence if e.modality == ModalityType.TABLE]
        image_items = [e for e in evidence if e.modality in (ModalityType.IMAGE, ModalityType.CAPTION)]

        # Check Text vs Table
        for t_item in text_items:
            for tbl_item in table_items:
                conflict = self._check_numerical_conflict(
                    t_item.content, tbl_item.content,
                    ModalityType.TEXT, t_item.evidence_id,
                    ModalityType.TABLE, tbl_item.evidence_id,
                )
                if conflict:
                    conflicts.append(conflict)

        # Check Text vs Visual Figure/Caption
        for t_item in text_items:
            for img_item in image_items:
                conflict = self._check_numerical_conflict(
                    t_item.content, img_item.content,
                    ModalityType.TEXT, t_item.evidence_id,
                    img_item.modality, img_item.evidence_id,
                )
                if conflict:
                    conflicts.append(conflict)

        # Check Table vs Visual Figure
        for tbl_item in table_items:
            for img_item in image_items:
                conflict = self._check_numerical_conflict(
                    tbl_item.content, img_item.content,
                    ModalityType.TABLE, tbl_item.evidence_id,
                    img_item.modality, img_item.evidence_id,
                )
                if conflict:
                    conflicts.append(conflict)

        # Check against claims if provided
        if claims:
            for claim in claims:
                claim_conflict = self._check_claim_discrepancy(claim, evidence)
                if claim_conflict and not any(c.description == claim_conflict.description for c in conflicts):
                    conflicts.append(claim_conflict)

        return conflicts

    def _extract_numbers_with_units(self, text: str) -> List[tuple[float, str]]:
        """Extract monetary, percentage, and numerical quantities with surrounding unit context."""
        extracted = []
        # Match dollar values ($XX M, $XX billion)
        dollar_matches = re.findall(r"\$(\d+(?:\.\d+)?)\s*(?:million|billion|M|B)?", text, re.IGNORECASE)
        for m in dollar_matches:
            try:
                extracted.append((float(m), "USD"))
            except ValueError:
                pass

        # Match percentages (XX%)
        pct_matches = re.findall(r"(\d+(?:\.\d+)?)\s*%", text)
        for m in pct_matches:
            try:
                extracted.append((float(m), "PCT"))
            except ValueError:
                pass

        return extracted

    def _check_numerical_conflict(
        self,
        content_a: str,
        content_b: str,
        mod_a: ModalityType,
        id_a: str,
        mod_b: ModalityType,
        id_b: str,
    ) -> Optional[CrossModalConflict]:
        """Detect if two evidence items sharing entity keywords report conflicting numbers."""
        # Find shared entity or temporal anchors
        entities_a = set(re.findall(r"\b(?:FY\d{2,4}|Q[1-4]|revenue|growth|profit|subscriptions|accuracy)\b", content_a, re.IGNORECASE))
        entities_b = set(re.findall(r"\b(?:FY\d{2,4}|Q[1-4]|revenue|growth|profit|subscriptions|accuracy)\b", content_b, re.IGNORECASE))

        common_entities = entities_a.intersection(entities_b)
        if not common_entities:
            return None

        # Check numbers with same units
        nums_a = self._extract_numbers_with_units(content_a)
        nums_b = self._extract_numbers_with_units(content_b)

        for val_a, unit_a in nums_a:
            for val_b, unit_b in nums_b:
                if unit_a == unit_b and abs(val_a - val_b) > 0.01:
                    # Discrepancy detected for common entity
                    anchor = ", ".join(list(common_entities))
                    return CrossModalConflict(
                        conflict_id=f"conf_{uuid.uuid4().hex[:6]}",
                        modality_a=mod_a,
                        evidence_id_a=id_a,
                        modality_b=mod_b,
                        evidence_id_b=id_b,
                        description=(
                            f"Numerical discrepancy for '{anchor}': {mod_a.value} reports {val_a}{unit_a} "
                            f"whereas {mod_b.value} reports {val_b}{unit_b}."
                        ),
                        suggested_action="Search for constant currency adjustments, footnotes, or fiscal period specifications.",
                    )
        return None

    def _check_claim_discrepancy(
        self,
        claim: AtomicClaim,
        evidence: List[CanonicalEvidence],
    ) -> Optional[CrossModalConflict]:
        """Check if claim assertion contradicts any specific evidence item."""
        claim_nums = self._extract_numbers_with_units(claim.claim_text)
        if not claim_nums:
            return None

        for ev in evidence:
            ev_nums = self._extract_numbers_with_units(ev.content)
            for c_val, c_unit in claim_nums:
                for e_val, e_unit in ev_nums:
                    if c_unit == e_unit and abs(c_val - e_val) > 0.01:
                        # Check if claim shares keywords with this evidence
                        c_words = set(re.findall(r"\b[A-Za-z]{4,}\b", claim.claim_text.lower()))
                        e_words = set(re.findall(r"\b[A-Za-z]{4,}\b", ev.content.lower()))
                        if len(c_words.intersection(e_words)) >= 2:
                            return CrossModalConflict(
                                conflict_id=f"conf_{uuid.uuid4().hex[:6]}",
                                claim_id=claim.claim_id,
                                modality_a=claim.target_modality or ModalityType.TEXT,
                                evidence_id_a=claim.primary_source_ref or "claim_draft",
                                modality_b=ev.modality,
                                evidence_id_b=ev.evidence_id,
                                description=(
                                    f"Claim '{claim.claim_id}' states {c_val}{c_unit}, but {ev.modality.value} "
                                    f"[{ev.evidence_id}] contains {e_val}{e_unit}."
                                ),
                                suggested_action="Reconcile claim with primary source citation.",
                            )
        return None
