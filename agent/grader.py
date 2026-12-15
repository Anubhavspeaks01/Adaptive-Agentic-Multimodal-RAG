"""Corrective RAG (CRAG) Chunk Relevance Grader.

Evaluates retrieved multimodal evidence units before generation, filtering out
irrelevant chunks and triggering query rewriting when relevant evidence is scarce.
"""

from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import List, Optional, Tuple
from generation.llm_client import MultimodalLLMClient, TokenUsage
from ingestion.schemas import CanonicalEvidence, ModalityType

logger = logging.getLogger(__name__)


@dataclass
class CRAGGradeResult:
    relevant_evidence: List[CanonicalEvidence]
    relevant_scores: List[float]
    needs_rewrite: bool
    rewritten_query: Optional[str]
    grade_summary: str
    token_usage: TokenUsage


class CRAGRelevanceGrader:
    """Grades retrieved chunks as relevant / ambiguous / irrelevant before generation."""

    def __init__(
        self,
        llm_client: Optional[MultimodalLLMClient] = None,
        relevance_threshold: float = 0.25,
    ):
        self.llm_client = llm_client or MultimodalLLMClient()
        self.relevance_threshold = relevance_threshold

    def grade(
        self,
        query: str,
        evidence: List[CanonicalEvidence],
        scores: List[float],
    ) -> CRAGGradeResult:
        """Grade retrieved evidence against query using Gemini (with deterministic heuristic fallback)."""
        if not evidence:
            return CRAGGradeResult(
                relevant_evidence=[],
                relevant_scores=[],
                needs_rewrite=True,
                rewritten_query=query,
                grade_summary="No evidence retrieved.",
                token_usage=TokenUsage(),
            )

        if self.llm_client.is_available:
            llm_res = self._grade_with_llm(query, evidence, scores)
            if llm_res is not None:
                return llm_res

        return self._grade_heuristic(query, evidence, scores)

    def _grade_with_llm(
        self,
        query: str,
        evidence: List[CanonicalEvidence],
        scores: List[float],
    ) -> Optional[CRAGGradeResult]:
        snippets = []
        image_paths = []
        for idx, ev in enumerate(evidence):
            cap = f" | Caption: {ev.caption}" if ev.caption else ""
            snippets.append(
                f"[{ev.evidence_id}] (Page {ev.page}, {ev.modality.value}{cap}): {ev.content[:700]}"
            )
            if ev.modality in (ModalityType.IMAGE, ModalityType.CAPTION) and ev.source_path and Path(ev.source_path).is_file():
                image_paths.append(ev.source_path)

        prompt = (
            "You are a CRAG (Corrective RAG) relevance grader. Evaluate each retrieved evidence item "
            "for whether it contains information directly useful for answering the query.\n"
            "Return JSON:\n"
            "{\n"
            '  "grades": [{"evidence_id": "...", "grade": "relevant"|"ambiguous"|"irrelevant"}],\n'
            '  "rewritten_query": "optional better search query if most chunks are irrelevant, else empty string"\n'
            "}\n\n"
            f"QUERY: {query}\n\n"
            "RETRIEVED EVIDENCE:\n" + "\n\n".join(snippets)
        )
        parsed, usage = self.llm_client.generate_json(
            prompt=prompt,
            system_prompt="You are a strict retrieval relevance grader. Output valid JSON only.",
            image_paths=image_paths[:4],
            temperature=0.0,
        )
        if not isinstance(parsed, dict) or not isinstance(parsed.get("grades"), list):
            return None

        grade_map = {}
        for g in parsed["grades"]:
            if isinstance(g, dict) and g.get("evidence_id"):
                grade_map[str(g["evidence_id"])] = str(g.get("grade", "ambiguous")).lower()

        kept_ev: List[CanonicalEvidence] = []
        kept_scores: List[float] = []
        ambig_ev: List[CanonicalEvidence] = []
        ambig_scores: List[float] = []
        irrel_ev: List[CanonicalEvidence] = []
        irrel_scores: List[float] = []

        for ev, sc in zip(evidence, scores):
            g = grade_map.get(ev.evidence_id, "ambiguous")
            if g == "relevant":
                kept_ev.append(ev)
                kept_scores.append(sc)
            elif g == "ambiguous":
                ambig_ev.append(ev)
                ambig_scores.append(sc)
            else:
                irrel_ev.append(ev)
                irrel_scores.append(sc)

        n_rel = len(kept_ev)
        # Always include ambiguous context after relevant chunks
        kept_ev.extend(ambig_ev)
        kept_scores.extend(ambig_scores)

        # Only drop irrelevant chunks aggressively when strong relevant chunks exist;
        # otherwise retain top-k ordering so multi-hop Recall@5 is preserved for the verifier.
        needs_rewrite = n_rel == 0
        if len(kept_ev) < min(4, len(evidence)) and n_rel == 0:
            for ev, sc in zip(irrel_ev, irrel_scores):
                kept_ev.append(ev)
                kept_scores.append(sc)
                if len(kept_ev) >= min(5, len(evidence)):
                    break

        rewritten = (parsed.get("rewritten_query") or "").strip() or None
        return CRAGGradeResult(
            relevant_evidence=kept_ev,
            relevant_scores=kept_scores,
            needs_rewrite=needs_rewrite,
            rewritten_query=rewritten,
            grade_summary=f"CRAG kept {len(kept_ev)}/{len(evidence)} chunks ({n_rel} relevant).",
            token_usage=usage,
        )

    def _grade_heuristic(
        self,
        query: str,
        evidence: List[CanonicalEvidence],
        scores: List[float],
    ) -> CRAGGradeResult:
        q_tokens = {
            t for t in re.findall(r"[a-zA-Z0-9_\-]+", query.lower())
            if len(t) > 2 and t not in {"what", "which", "where", "when", "does", "with", "that", "this", "from", "the", "and", "for"}
        }

        kept_ev: List[CanonicalEvidence] = []
        kept_scores: List[float] = []
        strong_hits = 0

        for ev, sc in zip(evidence, scores):
            text = f"{ev.section or ''} {ev.caption or ''} {ev.content}".lower()
            ev_tokens = set(re.findall(r"[a-zA-Z0-9_\-]+", text))
            lex_overlap = len(q_tokens.intersection(ev_tokens)) / max(len(q_tokens), 1)
            combined = 0.65 * float(sc) + 0.35 * lex_overlap

            if combined >= self.relevance_threshold or lex_overlap >= 0.25:
                kept_ev.append(ev)
                kept_scores.append(sc)
                if lex_overlap >= 0.25 or float(sc) >= 0.50:
                    strong_hits += 1

        if not kept_ev:
            kept_ev = evidence[:2]
            kept_scores = scores[:2]

        return CRAGGradeResult(
            relevant_evidence=kept_ev,
            relevant_scores=kept_scores,
            needs_rewrite=(strong_hits == 0),
            rewritten_query=None,
            grade_summary=f"Heuristic CRAG kept {len(kept_ev)}/{len(evidence)} chunks ({strong_hits} strong).",
            token_usage=TokenUsage(),
        )
