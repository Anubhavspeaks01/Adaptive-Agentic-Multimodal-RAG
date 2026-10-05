"""Vision-Language Model (VLM) & Grounded Candidate Generation (Milestone 4).

Generates draft answers grounded strictly in retrieved multimodal evidence
(text chunks, Markdown tables, and visual figure captions/images), citing specific evidence IDs.
"""

import logging
import os
import re
import uuid
from typing import List, Optional
from generation.base import AtomicClaim, CandidateAnswer, VisionLanguageModel
from ingestion.schemas import CanonicalEvidence, ModalityType

logger = logging.getLogger(__name__)


class GroundedVisionLanguageModel(VisionLanguageModel):
    """Grounded Candidate Generator supporting API VLMs and robust offline deterministic generation."""

    def __init__(
        self,
        model_name: str = "Qwen3-VL-8B-Instruct",
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.1,
    ):
        self.model_name = model_name
        self.api_base = api_base or os.getenv("VLM_API_BASE", "http://localhost:8000/v1")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", os.getenv("VLM_API_KEY", ""))
        self.temperature = temperature

    def generate_candidate_answer(
        self,
        query: str,
        evidence: List[CanonicalEvidence],
        system_prompt: Optional[str] = None,
    ) -> CandidateAnswer:
        """Generate candidate answer strictly citing retrieved evidence units."""
        answer_id = f"ans_{uuid.uuid4().hex[:8]}"

        if not evidence:
            return CandidateAnswer(
                answer_id=answer_id,
                query=query,
                answer_text="Insufficient evidence found in the document to answer the question.",
                claims=[],
                evidence_used=[],
            )

        # Try online LLM API if key is available
        llm_answer = self._try_api_generation(query, evidence, system_prompt)
        if llm_answer:
            cited_ids = self._extract_citations(llm_answer, evidence)
            candidate = CandidateAnswer(
                answer_id=answer_id,
                query=query,
                answer_text=llm_answer,
                claims=[],
                evidence_used=cited_ids or [ev.evidence_id for ev in evidence[:3]],
            )
            candidate.claims = self.decompose_into_atomic_claims(candidate)
            return candidate

        # Offline grounded synthesis
        synthesized_text, used_ev_ids = self._synthesize_grounded_answer(query, evidence)
        candidate = CandidateAnswer(
            answer_id=answer_id,
            query=query,
            answer_text=synthesized_text,
            claims=[],
            evidence_used=used_ev_ids,
        )
        candidate.claims = self.decompose_into_atomic_claims(candidate)
        return candidate

    def decompose_into_atomic_claims(
        self,
        candidate_answer: CandidateAnswer,
    ) -> List[AtomicClaim]:
        """Decompose candidate answer into fine-grained atomic factual assertions (Milestone 5)."""
        from verification.decomposer import AtomicClaimDecomposer
        decomposer = AtomicClaimDecomposer()
        return decomposer.decompose(candidate_answer)

    def _try_api_generation(
        self,
        query: str,
        evidence: List[CanonicalEvidence],
        system_prompt: Optional[str],
    ) -> Optional[str]:
        """Attempt generating answer using OpenAI-compatible API if key or endpoint is active."""
        if not self.api_key or self.api_key.startswith("sk-proj-placeholder"):
            return None

        try:
            from openai import OpenAI
            client = OpenAI(base_url=self.api_base, api_key=self.api_key)
            
            context_blocks = []
            for ev in evidence:
                tag = f"[{ev.evidence_id}] (Page {ev.page}, Modality: {ev.modality.value}):\n{ev.content}"
                context_blocks.append(tag)
            full_context = "\n\n".join(context_blocks)

            prompt = (
                f"You are a multimodal research assistant. Answer the user query using ONLY the provided evidence.\n"
                f"Cite the evidence ID in square brackets e.g. [{evidence[0].evidence_id}] for every factual claim.\n\n"
                f"EVIDENCE:\n{full_context}\n\n"
                f"QUERY: {query}\n\n"
                f"GROUNDED ANSWER:"
            )

            response = client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt or "You are a factual research assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=1000,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.debug(f"API generation fallback triggered: {e}")
            return None

    def _synthesize_grounded_answer(
        self,
        query: str,
        evidence: List[CanonicalEvidence],
    ) -> tuple[str, List[str]]:
        """Grounded synthesis connecting textual, tabular, and visual evidence snippets."""
        used_ids = []
        text_ev = [e for e in evidence if e.modality == ModalityType.TEXT]
        table_ev = [e for e in evidence if e.modality == ModalityType.TABLE]
        image_ev = [e for e in evidence if e.modality in (ModalityType.IMAGE, ModalityType.CAPTION)]

        answer_parts = []

        # 1. Textual synthesis
        if text_ev:
            top_t = text_ev[0]
            used_ids.append(top_t.evidence_id)
            # Extract first 2 relevant sentences from text
            content_cleaned = top_t.content.strip()
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", content_cleaned) if len(s.strip()) > 15]
            lead_text = " ".join(sentences[:2]) if sentences else content_cleaned[:200]
            answer_parts.append(f"Based on the text on Page {top_t.page}, {lead_text} [{top_t.evidence_id}].")

        # 2. Tabular synthesis
        if table_ev:
            top_tbl = table_ev[0]
            used_ids.append(top_tbl.evidence_id)
            tbl_lines = [l.strip() for l in top_tbl.content.split("\n") if "|" in l or "," in l]
            sample_rows = " ; ".join(tbl_lines[:3]) if tbl_lines else top_tbl.content[:150]
            answer_parts.append(f"The tabular data on Page {top_tbl.page} records: {sample_rows} [{top_tbl.evidence_id}].")

        # 3. Figure & Visual synthesis
        if image_ev:
            top_img = image_ev[0]
            used_ids.append(top_img.evidence_id)
            fig_desc = top_img.content.strip()
            if fig_desc.startswith("Visual figure on page"):
                fig_desc = f"Figure on Page {top_img.page} demonstrates the visual data trend"
            answer_parts.append(f"Furthermore, {fig_desc} [{top_img.evidence_id}].")

        if not answer_parts:
            # Fallback to general evidence
            for ev in evidence[:3]:
                used_ids.append(ev.evidence_id)
                answer_parts.append(f"Evidence from Page {ev.page}: {ev.content[:150]} [{ev.evidence_id}].")

        final_text = " ".join(answer_parts)
        return final_text, used_ids

    def _extract_citations(self, text: str, evidence: List[CanonicalEvidence]) -> List[str]:
        """Extract all evidence citation tags from text."""
        cited = []
        ev_id_map = {e.evidence_id: e.evidence_id for e in evidence}
        found_matches = re.findall(r"\[([a-zA-Z0-9_\-]+)\]", text)
        for m in found_matches:
            if m in ev_id_map and m not in cited:
                cited.append(m)
        return cited
