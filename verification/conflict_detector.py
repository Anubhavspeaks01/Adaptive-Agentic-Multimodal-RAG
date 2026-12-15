"""Cross-Modal Conflict Detector (Milestone 6).

Detects inter-modality contradictions and discrepancies across text chunks,
tabular cell records, and visual figures/captions (domain-agnostic via Gemini + numeric fallback).
"""

import logging
from pathlib import Path
import re
import uuid
from typing import List, Optional
from generation.base import AtomicClaim
from generation.llm_client import MultimodalLLMClient, TokenUsage
from ingestion.schemas import CanonicalEvidence, ModalityType
from verification.base import ConflictDetector, CrossModalConflict

logger = logging.getLogger(__name__)


class CrossModalConflictDetector(ConflictDetector):
    """Detects factual and numerical disagreements across modalities in retrieved evidence."""

    def __init__(self, llm_client: Optional[MultimodalLLMClient] = None):
        self.llm_client = llm_client or MultimodalLLMClient()
        self.last_token_usage = TokenUsage()

    def detect_conflicts(
        self,
        evidence: List[CanonicalEvidence],
        claims: Optional[List[AtomicClaim]] = None,
    ) -> List[CrossModalConflict]:
        """Examine evidence units (and optional claims) for cross-modal discrepancies."""
        self.last_token_usage = TokenUsage()
        if not evidence:
            return []

        distinct_modalities = {e.modality for e in evidence}
        if len(distinct_modalities) < 2:
            return []

        if self.llm_client.is_available and len(evidence) >= 2:
            llm_conflicts = self._detect_with_llm(evidence, claims)
            if llm_conflicts is not None:
                return llm_conflicts

        return self._detect_heuristic(evidence, claims)

    def _detect_with_llm(
        self,
        evidence: List[CanonicalEvidence],
        claims: Optional[List[AtomicClaim]],
    ) -> Optional[List[CrossModalConflict]]:
        ev_map = {e.evidence_id: e for e in evidence}
        ev_blocks = []
        image_paths = []
        seen_imgs = set()

        for ev in evidence:
            cap = f" | Caption: {ev.caption}" if ev.caption else ""
            ev_blocks.append(f"[{ev.evidence_id}] (Page {ev.page}, {ev.modality.value}{cap}):\n{ev.content[:1000]}")
            if ev.modality in (ModalityType.IMAGE, ModalityType.CAPTION) and ev.source_path and Path(ev.source_path).is_file() and ev.source_path not in seen_imgs:
                image_paths.append(ev.source_path)
                seen_imgs.add(ev.source_path)

        claims_txt = ""
        if claims:
            claims_txt = "\n\nCLAIMS:\n" + "\n".join(f"- {c.claim_id}: {c.claim_text}" for c in claims)

        prompt = (
            "Inspect the retrieved multimodal evidence (text, tables, figures/captions) for genuine factual "
            "or numerical contradictions across sources or against the claims. Only flag real contradictions "
            "about the SAME entity/metric/time-period (do NOT flag different models/datasets/periods as conflicts unless a source confuses them).\n"
            "Return JSON:\n"
            '{"conflicts": [{"evidence_id_a": "...", "evidence_id_b": "...", "claim_id": null, "description": "...", "suggested_action": "..."}]}\n'
            'If no conflicts exist, return {"conflicts": []}.\n\n'
            "EVIDENCE:\n" + "\n\n".join(ev_blocks) + claims_txt
        )

        parsed, usage = self.llm_client.generate_json(
            prompt=prompt,
            system_prompt="You are a cross-modal consistency auditor. Output valid JSON only.",
            image_paths=image_paths[:4],
            temperature=0.0,
        )
        self.last_token_usage.add(usage)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("conflicts"), list):
            return None

        conflicts: List[CrossModalConflict] = []
        for item in parsed["conflicts"]:
            if not isinstance(item, dict):
                continue
            id_a = str(item.get("evidence_id_a", ""))
            id_b = str(item.get("evidence_id_b", ""))
            if id_a not in ev_map or id_b not in ev_map:
                continue
            conflicts.append(
                CrossModalConflict(
                    conflict_id=f"conf_{uuid.uuid4().hex[:6]}",
                    claim_id=str(item["claim_id"]) if item.get("claim_id") else None,
                    modality_a=ev_map[id_a].modality,
                    evidence_id_a=id_a,
                    modality_b=ev_map[id_b].modality,
                    evidence_id_b=id_b,
                    description=str(item.get("description", "Cross-modal discrepancy detected.")),
                    suggested_action=str(item.get("suggested_action", "Search footnotes, captions, or methodology sections.")),
                )
            )
        return conflicts

    def _detect_heuristic(
        self,
        evidence: List[CanonicalEvidence],
        claims: Optional[List[AtomicClaim]] = None,
    ) -> List[CrossModalConflict]:
        conflicts: List[CrossModalConflict] = []

        text_items = [e for e in evidence if e.modality == ModalityType.TEXT]
        table_items = [e for e in evidence if e.modality == ModalityType.TABLE]
        image_items = [e for e in evidence if e.modality in (ModalityType.IMAGE, ModalityType.CAPTION)]

        for t_item in text_items:
            for tbl_item in table_items:
                c = self._check_numerical_conflict(
                    t_item.content, tbl_item.content,
                    ModalityType.TEXT, t_item.evidence_id,
                    ModalityType.TABLE, tbl_item.evidence_id,
                )
                if c:
                    conflicts.append(c)

        for t_item in text_items:
            for img_item in image_items:
                c = self._check_numerical_conflict(
                    t_item.content, img_item.content,
                    ModalityType.TEXT, t_item.evidence_id,
                    img_item.modality, img_item.evidence_id,
                )
                if c:
                    conflicts.append(c)

        for tbl_item in table_items:
            for img_item in image_items:
                c = self._check_numerical_conflict(
                    tbl_item.content, img_item.content,
                    ModalityType.TABLE, tbl_item.evidence_id,
                    img_item.modality, img_item.evidence_id,
                )
                if c:
                    conflicts.append(c)

        if claims:
            for claim in claims:
                claim_conflict = self._check_claim_discrepancy(claim, evidence)
                if claim_conflict and not any(c.description == claim_conflict.description for c in conflicts):
                    conflicts.append(claim_conflict)

        return conflicts

    def _extract_numbers_with_units(self, text: str) -> List[tuple[float, str]]:
        extracted = []
        for m in re.findall(r"\$(\d+(?:\.\d+)?)\s*(?:million|billion|M|B)?", text, re.IGNORECASE):
            try:
                extracted.append((float(m), "USD"))
            except ValueError:
                pass
        for m in re.findall(r"(\d+(?:\.\d+)?)\s*%", text):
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
        anchor_pat = r"\b(?:FY\d{2,4}|Q[1-4]|revenue|growth|profit|subscriptions|accuracy|bleu|rouge|f1|throughput|latency)\b"
        entities_a = set(re.findall(anchor_pat, content_a, re.IGNORECASE))
        entities_b = set(re.findall(anchor_pat, content_b, re.IGNORECASE))

        common_entities = entities_a.intersection(entities_b)
        if not common_entities:
            return None

        nums_a = self._extract_numbers_with_units(content_a)
        nums_b = self._extract_numbers_with_units(content_b)

        for val_a, unit_a in nums_a:
            for val_b, unit_b in nums_b:
                if unit_a == unit_b and abs(val_a - val_b) > 0.01:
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
                        suggested_action="Search for basis footnotes, units, captions, or scope specifications.",
                    )
        return None

    def _check_claim_discrepancy(
        self,
        claim: AtomicClaim,
        evidence: List[CanonicalEvidence],
    ) -> Optional[CrossModalConflict]:
        claim_nums = self._extract_numbers_with_units(claim.claim_text)
        if not claim_nums:
            return None

        for ev in evidence:
            ev_nums = self._extract_numbers_with_units(ev.content)
            for c_val, c_unit in claim_nums:
                for e_val, e_unit in ev_nums:
                    if c_unit == e_unit and abs(c_val - e_val) > 0.01:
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
