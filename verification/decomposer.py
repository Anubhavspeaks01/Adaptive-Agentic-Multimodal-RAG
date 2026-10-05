"""Atomic Claim Decomposition and Attribution (Milestone 5).

Deconstructs candidate answers into fine-grained atomic factual assertions,
ensuring each claim contains exactly one testable proposition mapped to its target modality.
"""

import logging
import re
from typing import List, Optional
from generation.base import AtomicClaim, CandidateAnswer
from ingestion.schemas import ModalityType

logger = logging.getLogger(__name__)


class AtomicClaimDecomposer:
    """Decomposes compound sentences into single-assertion atomic claims."""

    def __init__(self, llm_client=None):
        self.llm_client = llm_client

    def decompose(self, candidate_answer: CandidateAnswer) -> List[AtomicClaim]:
        """Decompose CandidateAnswer into a list of atomic claims."""
        text = candidate_answer.answer_text.strip()
        if not text:
            return []

        claims: List[AtomicClaim] = []
        claim_idx = 1

        # Split into main sentences first
        raw_sentences = re.split(r"(?<=[.!?])\s+", text)

        for sent in raw_sentences:
            sent_clean = sent.strip()
            if not sent_clean or len(sent_clean) < 10:
                continue

            # Extract cited evidence ID from sentence if present
            citation_match = re.search(r"\[([a-zA-Z0-9_\-]+)\]", sent_clean)
            primary_ref = citation_match.group(1) if citation_match else None
            # Clean citations from sentence text for claim formulation
            sent_no_citations = re.sub(r"\[[a-zA-Z0-9_\-]+\]", "", sent_clean).strip()

            # Decompose compound clauses
            atomic_propositions = self._split_into_atomic_propositions(sent_no_citations)

            for prop in atomic_propositions:
                if not prop or len(prop) < 8:
                    continue

                modality = self._infer_claim_modality(prop)

                claims.append(
                    AtomicClaim(
                        claim_id=f"claim_{claim_idx}",
                        claim_text=prop,
                        answer_id=candidate_answer.answer_id,
                        target_modality=modality,
                        primary_source_ref=primary_ref,
                    )
                )
                claim_idx += 1

        return claims

    def _split_into_atomic_propositions(self, sentence: str) -> List[str]:
        """Split a sentence along conjunctions and comparison clauses into atomic propositions."""
        # Normalize punctuation
        s = sentence.strip().rstrip(".")
        
        # Split delimiters that separate distinct factual claims
        delimiters = [
            r",\s+(?:matching|aligning with|confirming|opposing|contradicting)\s+",
            r",\s+(?:while|whereas|however|although|and\s+shows|which\s+indicates)\s+",
            r";\s*",
            r"\s+and\s+(?=[a-z0-9A-Z\s]+(?:increased|decreased|reached|records|shows|was|is|grew))",
        ]

        pattern = "|".join(f"(?:{d})" for d in delimiters)
        parts = re.split(pattern, s, flags=re.IGNORECASE)

        results = []
        for p in parts:
            p_clean = p.strip()
            if p_clean:
                # Capitalize first letter and add period
                p_fmt = p_clean[0].upper() + p_clean[1:]
                if not p_fmt.endswith("."):
                    p_fmt += "."
                results.append(p_fmt)

        return results if results else [s + "."]

    def _infer_claim_modality(self, text: str) -> ModalityType:
        """Infer target modality from vocabulary in the atomic claim."""
        t = text.lower()
        if any(k in t for k in ["table", "tabular", "row", "column", "records:", "cell"]):
            return ModalityType.TABLE
        if any(k in t for k in ["figure", "chart", "plot", "graph", "diagram", "visual", "demonstrates"]):
            return ModalityType.IMAGE
        if any(k in t for k in ["caption", "footnote", "note on page"]):
            return ModalityType.CAPTION
        return ModalityType.TEXT
