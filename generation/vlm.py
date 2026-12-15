"""Vision-Language Model (VLM) & Grounded Candidate Generation (Milestone 4).

Generates draft answers grounded strictly in retrieved multimodal evidence
(text chunks, Markdown tables, and visual figure images + descriptions),
citing specific evidence IDs and tracking token usage.
"""

import logging
from pathlib import Path
import re
from typing import List, Optional
from generation.base import AtomicClaim, CandidateAnswer, VisionLanguageModel
from generation.llm_client import MultimodalLLMClient, TokenUsage
from ingestion.schemas import CanonicalEvidence, ModalityType

logger = logging.getLogger(__name__)


class GroundedVisionLanguageModel(VisionLanguageModel):
    """Grounded Candidate Generator using Gemini / OpenAI multimodal APIs with offline deterministic fallback."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: Optional[float] = None,
        llm_client: Optional[MultimodalLLMClient] = None,
    ):
        self.llm_client = llm_client or MultimodalLLMClient(
            model_name=model_name,
            api_base=api_base,
            api_key=api_key,
            temperature=temperature,
        )
        self.model_name = self.llm_client.model_name

    def generate_candidate_answer(
        self,
        query: str,
        evidence: List[CanonicalEvidence],
        system_prompt: Optional[str] = None,
        include_images: bool = True,
        decompose_claims: bool = True,
    ) -> CandidateAnswer:
        """Generate candidate answer strictly citing retrieved multimodal evidence units."""
        import uuid
        answer_id = f"ans_{uuid.uuid4().hex[:8]}"

        if not evidence:
            return CandidateAnswer(
                answer_id=answer_id,
                query=query,
                answer_text="Insufficient evidence found in the document to answer the question.",
                claims=[],
                evidence_used=[],
                token_usage={},
            )

        # Try online multimodal VLM API (Gemini primary, OpenAI-compatible fallback)
        llm_answer, usage = self._try_api_generation(
            query=query,
            evidence=evidence,
            system_prompt=system_prompt,
            include_images=include_images,
        )
        if llm_answer:
            cited_ids = self._extract_citations(llm_answer, evidence)
            candidate = CandidateAnswer(
                answer_id=answer_id,
                query=query,
                answer_text=llm_answer,
                claims=[],
                evidence_used=cited_ids or [ev.evidence_id for ev in evidence[:3]],
                token_usage=usage.to_dict(),
            )
            if decompose_claims:
                candidate.claims = self.decompose_into_atomic_claims(candidate)
            return candidate

        # Offline grounded synthesis fallback
        synthesized_text, used_ev_ids = self._synthesize_grounded_answer(query, evidence)
        candidate = CandidateAnswer(
            answer_id=answer_id,
            query=query,
            answer_text=synthesized_text,
            claims=[],
            evidence_used=used_ev_ids,
            token_usage={},
        )
        if decompose_claims:
            candidate.claims = self.decompose_into_atomic_claims(candidate)
        return candidate

    def decompose_into_atomic_claims(
        self,
        candidate_answer: CandidateAnswer,
    ) -> List[AtomicClaim]:
        """Decompose candidate answer into fine-grained atomic factual assertions."""
        from verification.decomposer import AtomicClaimDecomposer
        decomposer = AtomicClaimDecomposer(llm_client=self.llm_client)
        return decomposer.decompose(candidate_answer)

    def _try_api_generation(
        self,
        query: str,
        evidence: List[CanonicalEvidence],
        system_prompt: Optional[str],
        include_images: bool = True,
    ) -> tuple[Optional[str], TokenUsage]:
        """Call MultimodalLLMClient attaching both textual/table blocks and visual figure images."""
        if not self.llm_client.is_available:
            return None, TokenUsage()

        context_blocks: List[str] = []
        image_paths: List[str] = []
        seen_images = set()

        for ev in evidence:
            sec_str = f", Section: {ev.section}" if ev.section else ""
            cap_str = f"\nCaption: {ev.caption}" if ev.caption else ""
            tag = (
                f"[{ev.evidence_id}] (Page {ev.page}, Modality: {ev.modality.value}{sec_str}):"
                f"{cap_str}\n{ev.content}"
            )
            context_blocks.append(tag)

            if (
                include_images
                and ev.modality in (ModalityType.IMAGE, ModalityType.CAPTION)
                and ev.source_path
                and Path(ev.source_path).is_file()
                and ev.source_path not in seen_images
            ):
                image_paths.append(ev.source_path)
                seen_images.add(ev.source_path)

        full_context = "\n\n".join(context_blocks)
        img_note = (
            f"\nNote: {len(image_paths)} visual figure image(s) from the retrieved evidence are attached. "
            "Inspect their axes, values, labels, and diagram structure directly."
            if image_paths
            else ""
        )

        prompt = (
            "You are a rigorous multimodal research assistant. Answer the user query using ONLY the provided evidence.\n"
            "Rules:\n"
            f"1. Cite the exact evidence ID in square brackets, e.g. [{evidence[0].evidence_id}], for every factual claim.\n"
            "2. Report exact numbers, units, table cells, and visual chart values faithfully.\n"
            "3. If two evidence items conflict (e.g., text vs. figure/table), explicitly state both values and their citations.\n"
            "4. If the provided evidence does not contain enough information to answer, clearly state what is missing.\n"
            f"{img_note}\n\n"
            f"EVIDENCE:\n{full_context}\n\n"
            f"QUERY: {query}\n\n"
            "GROUNDED ANSWER:"
        )

        sys_msg = system_prompt or (
            "You are a factual multimodal document QA assistant. Never fabricate facts outside the provided evidence."
        )

        resp = self.llm_client.generate(
            prompt=prompt,
            system_prompt=sys_msg,
            image_paths=image_paths,
            temperature=self.llm_client.temperature,
        )
        if resp is None or not resp.text:
            return None, TokenUsage()
        return resp.text, resp.usage

    def _synthesize_grounded_answer(
        self,
        query: str,
        evidence: List[CanonicalEvidence],
    ) -> tuple[str, List[str]]:
        """Offline grounded synthesis fallback when no API key is configured."""
        if not evidence:
            return "Insufficient evidence found in the document to answer the question.", []

        q_tokens = set(re.findall(r"[a-zA-Z0-9_\-]+", query.lower()))
        stopwords = {
            "what", "is", "the", "how", "and", "does", "do", "it", "to", "in", "of",
            "for", "with", "a", "an", "on", "are", "was", "were", "by", "that", "this",
            "from", "as", "at", "be", "or", "compare", "between", "versus", "vs", "which",
        }
        content_q_tokens = {t for t in q_tokens if t not in stopwords and len(t) > 2}

        scored_evidence: List[tuple[CanonicalEvidence, float]] = []
        for ev in evidence:
            ev_text = f"{ev.section or ''} {ev.content} {ev.caption or ''}".lower()
            ev_tokens = set(re.findall(r"[a-zA-Z0-9_\-]+", ev_text))
            overlap = len(content_q_tokens.intersection(ev_tokens))
            score = overlap / max(len(content_q_tokens), 1)

            if f"page {ev.page}" in query.lower():
                score += 0.3
            if ev.modality == ModalityType.TABLE and any(k in query.lower() for k in ["table", "metric", "tabular", "row"]):
                score += 0.2
            if ev.modality in (ModalityType.IMAGE, ModalityType.CAPTION) and any(k in query.lower() for k in ["figure", "chart", "diagram", "plot"]):
                score += 0.2

            scored_evidence.append((ev, score))

        scored_evidence.sort(key=lambda x: x[1], reverse=True)
        max_score = scored_evidence[0][1] if scored_evidence else 0.0
        if max_score == 0.0 and len(content_q_tokens) > 0:
            return f"The provided document does not contain sufficient evidence to answer: '{query}'.", []

        used_ids = []
        answer_parts = []
        seen_passages = set()

        for ev, score in scored_evidence[:4]:
            if score < 0.05 and len(answer_parts) >= 2:
                continue

            content_clean = ev.content.strip()
            if not content_clean:
                continue

            if ev.modality == ModalityType.TABLE:
                lines = [l.strip() for l in content_clean.split("\n") if l.strip()]
                matching_lines = [l for l in lines if any(t in l.lower() for t in content_q_tokens)]
                sample_lines = matching_lines[:3] if matching_lines else lines[:3]
                table_snippet = " ; ".join(sample_lines)
                table_cap = f" ({ev.caption})" if ev.caption else ""
                part = f"Table on Page {ev.page}{table_cap} records: {table_snippet} [{ev.evidence_id}]."
            elif ev.modality in (ModalityType.IMAGE, ModalityType.CAPTION):
                desc = ev.caption or content_clean
                if desc.startswith("Visual figure on page"):
                    desc = f"Figure on Page {ev.page} depicts relevant visual data"
                part = f"Figure on Page {ev.page} indicates: {desc} [{ev.evidence_id}]."
            else:
                raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", content_clean) if len(s.strip()) > 20]
                scored_sentences = [
                    (s, len(content_q_tokens.intersection(set(re.findall(r"[a-zA-Z0-9_\-]+", s.lower())))))
                    for s in raw_sentences
                ]
                scored_sentences.sort(key=lambda x: x[1], reverse=True)
                top_sentences = [s for s, sc in scored_sentences if sc > 0][:2]
                if not top_sentences and raw_sentences:
                    top_sentences = raw_sentences[:2]
                lead_text = " ".join(top_sentences) if top_sentences else content_clean[:250]
                part = f"According to Page {ev.page}, {lead_text} [{ev.evidence_id}]."

            if part not in seen_passages:
                answer_parts.append(part)
                used_ids.append(ev.evidence_id)
                seen_passages.add(part)

        if not answer_parts:
            top_ev = evidence[0]
            used_ids.append(top_ev.evidence_id)
            answer_parts.append(f"Based on Page {top_ev.page}, {top_ev.content[:200]} [{top_ev.evidence_id}].")

        return " ".join(answer_parts), used_ids

    def _extract_citations(self, text: str, evidence: List[CanonicalEvidence]) -> List[str]:
        """Extract all evidence citation tags from text."""
        cited = []
        ev_id_map = {e.evidence_id: e.evidence_id for e in evidence}
        found_matches = re.findall(r"\[([a-zA-Z0-9_\-]+)\]", text)
        for m in found_matches:
            if m in ev_id_map and m not in cited:
                cited.append(m)
        return cited
