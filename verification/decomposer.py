"""Atomic Claim Decomposition and Attribution (Milestone 5).

Deconstructs candidate answers into fine-grained atomic factual assertions using
Gemini LLM semantic decomposition (when available) with deterministic regex fallback.
"""

import logging
import re
from typing import List, Optional
from generation.base import AtomicClaim, CandidateAnswer
from generation.llm_client import MultimodalLLMClient, TokenUsage
from ingestion.schemas import ModalityType

logger = logging.getLogger(__name__)


class AtomicClaimDecomposer:
    """Decomposes compound candidate answers into single-assertion atomic claims."""

    def __init__(self, llm_client: Optional[MultimodalLLMClient] = None, use_llm: bool = False):
        self.llm_client = llm_client or MultimodalLLMClient()
        self.use_llm = use_llm
        self.last_token_usage = TokenUsage()

    def decompose(self, candidate_answer: CandidateAnswer) -> List[AtomicClaim]:
        """Decompose CandidateAnswer into a list of atomic claims."""
        self.last_token_usage = TokenUsage()
        text = candidate_answer.answer_text.strip()
        if not text:
            return []

        lower_t = text.lower()
        if (
            lower_t.startswith("insufficient evidence found")
            or lower_t.startswith("the provided document does not contain sufficient evidence")
            or ("does not contain" in lower_t and len(text) < 260)
        ):
            return []

        if self.use_llm and self.llm_client.is_available:
            llm_claims = self._decompose_with_llm(candidate_answer)
            if llm_claims:
                return llm_claims

        return self._decompose_heuristic(candidate_answer)

    def _decompose_with_llm(self, candidate_answer: CandidateAnswer) -> Optional[List[AtomicClaim]]:
        prompt = (
            "Decompose the candidate answer into independent, self-contained atomic factual claims.\n"
            "For each claim, preserve the cited evidence ID (if any) and infer the target modality.\n"
            "Return JSON:\n"
            '{"claims": [{"claim_text": "...", "target_modality": "text"|"table"|"image"|"caption", "primary_source_ref": "evidence_id or null"}]}\n\n'
            f"CANDIDATE ANSWER:\n{candidate_answer.answer_text}"
        )
        parsed, usage = self.llm_client.generate_json(
            prompt=prompt,
            system_prompt="You decompose answers into verifiable atomic claims. Output valid JSON only.",
            temperature=0.0,
        )
        self.last_token_usage.add(usage)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("claims"), list):
            return None

        valid_mods = {m.value: m for m in ModalityType}
        claims: List[AtomicClaim] = []
        for idx, item in enumerate(parsed["claims"], start=1):
            if not isinstance(item, dict):
                continue
            c_text = str(item.get("claim_text", "")).strip()
            if len(c_text) < 8:
                continue
            mod_str = str(item.get("target_modality", "text")).lower()
            mod = valid_mods.get(mod_str, self._infer_claim_modality(c_text))
            ref = item.get("primary_source_ref")
            ref_str = str(ref).strip() if ref and str(ref).lower() != "null" else None
            claims.append(
                AtomicClaim(
                    claim_id=f"claim_{idx}",
                    claim_text=c_text,
                    answer_id=candidate_answer.answer_id,
                    target_modality=mod,
                    primary_source_ref=ref_str,
                )
            )
        return claims if claims else None

    def _decompose_heuristic(self, candidate_answer: CandidateAnswer) -> List[AtomicClaim]:
        text = candidate_answer.answer_text.strip()
        claims: List[AtomicClaim] = []
        claim_idx = 1

        passage_pattern = re.compile(r"([^\[]+\[[a-zA-Z0-9_\-]+\]\.?)", re.DOTALL)
        passages = passage_pattern.findall(text)
        if not passages:
            passages = [text]

        for passage in passages:
            passage_clean = passage.strip()
            if not passage_clean or len(passage_clean) < 10:
                continue

            citation_match = re.search(r"\[([a-zA-Z0-9_\-]+)\]", passage_clean)
            primary_ref = citation_match.group(1) if citation_match else None

            passage_no_citations = re.sub(r"\[[a-zA-Z0-9_\-]+\]", "", passage_clean).strip()
            passage_no_citations = re.sub(
                r"^(?:based on (?:the )?(?:text|data|content)?\s*(?:on )?page \d+,?\s*|according to (?:page \d+|the text on page \d+),?\s*|the text on page \d+ states that\s*|furthermore,?\s*|in summary,?\s*)",
                "",
                passage_no_citations,
                flags=re.IGNORECASE,
            ).strip()

            raw_sentences = re.split(r"(?<=[.!?])\s+", passage_no_citations)
            for sent in raw_sentences:
                sent_clean = sent.strip()
                if not sent_clean or len(sent_clean) < 10:
                    continue
                for prop in self._split_into_atomic_propositions(sent_clean):
                    if not prop or len(prop) < 8:
                        continue
                    claims.append(
                        AtomicClaim(
                            claim_id=f"claim_{claim_idx}",
                            claim_text=prop,
                            answer_id=candidate_answer.answer_id,
                            target_modality=self._infer_claim_modality(prop),
                            primary_source_ref=primary_ref,
                        )
                    )
                    claim_idx += 1

        return claims

    def _split_into_atomic_propositions(self, sentence: str) -> List[str]:
        s = sentence.strip().rstrip(".")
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
                p_fmt = p_clean[0].upper() + p_clean[1:]
                if not p_fmt.endswith("."):
                    p_fmt += "."
                results.append(p_fmt)

        return results if results else [s + "."]

    def _infer_claim_modality(self, text: str) -> ModalityType:
        t = text.lower()
        if any(k in t for k in ["table", "tabular", "row", "column", "records:", "cell"]):
            return ModalityType.TABLE
        if any(k in t for k in ["figure", "chart", "plot", "graph", "diagram", "visual", "demonstrates"]):
            return ModalityType.IMAGE
        if any(k in t for k in ["caption", "footnote", "note on page"]):
            return ModalityType.CAPTION
        return ModalityType.TEXT
