"""Cross-Modal Evidence Verification Engine (Milestone 6).

Implements the formal 4-state verification model (SUPPORTED, CONTRADICTED, INSUFFICIENT, UNSUPPORTED)
with explicit support-type classification (direct_text, direct_visual, cross_modal, inferred)
and per-claim confidence scoring.
"""

import logging
from pathlib import Path
import re
from typing import Dict, List, Optional, Set
from generation.base import AtomicClaim
from generation.llm_client import MultimodalLLMClient, TokenUsage
from ingestion.schemas import CanonicalEvidence, ModalityType
from verification.base import (
    ClaimVerificationResult,
    SupportType,
    VerificationStatus,
    Verifier,
)
from verification.scoring import compute_claim_confidence, normalize_retrieval_scores

logger = logging.getLogger(__name__)


class CrossModalEvidenceVerifier(Verifier):
    """Evaluates atomic claims against retrieved multimodal evidence (text, tables, images)."""

    def __init__(
        self,
        sufficiency_threshold: float = 0.75,
        llm_client: Optional[MultimodalLLMClient] = None,
    ):
        self.sufficiency_threshold = sufficiency_threshold
        self.llm_client = llm_client or MultimodalLLMClient()
        self.last_token_usage = TokenUsage()

    def verify_claims(
        self,
        claims: List[AtomicClaim],
        evidence: List[CanonicalEvidence],
        retrieval_scores: Optional[List[float]] = None,
    ) -> List[ClaimVerificationResult]:
        """Verify each atomic claim against retrieved multimodal evidence."""
        self.last_token_usage = TokenUsage()
        if not claims:
            return []

        avg_ret, score_map = normalize_retrieval_scores(evidence, retrieval_scores)
        default_rel = avg_ret if retrieval_scores else 0.75

        if self.llm_client.is_available and evidence:
            llm_results = self._verify_with_llm(claims, evidence, score_map, default_rel)
            if llm_results:
                return llm_results

        return [
            self._verify_single_claim_heuristic(claim, evidence, score_map, default_rel)
            for claim in claims
        ]

    @staticmethod
    def _infer_support_type_from_evidence(
        status: VerificationStatus,
        supporting_ids: List[str],
        ev_map: Dict[str, CanonicalEvidence],
        raw_support_type: Optional[str] = None,
    ) -> SupportType:
        if status in (VerificationStatus.CONTRADICTED, VerificationStatus.UNSUPPORTED, VerificationStatus.INSUFFICIENT):
            return SupportType.NONE
        if not supporting_ids:
            return SupportType.INFERRED

        supp_mods = {
            ev_map[eid].modality for eid in supporting_ids if eid in ev_map
        }
        has_visual = any(m in (ModalityType.IMAGE, ModalityType.CAPTION) for m in supp_mods)
        has_non_visual = any(m in (ModalityType.TEXT, ModalityType.TABLE) for m in supp_mods)

        if raw_support_type:
            raw_l = raw_support_type.lower().strip()
            if raw_l == "inferred":
                return SupportType.INFERRED
            if raw_l == "cross_modal" or (has_visual and has_non_visual):
                return SupportType.CROSS_MODAL
            if raw_l == "direct_visual" or has_visual:
                return SupportType.DIRECT_VISUAL
            if raw_l == "direct_text":
                return SupportType.DIRECT_TEXT

        if has_visual and has_non_visual:
            return SupportType.CROSS_MODAL
        if has_visual:
            return SupportType.DIRECT_VISUAL
        return SupportType.DIRECT_TEXT

    def _verify_with_llm(
        self,
        claims: List[AtomicClaim],
        evidence: List[CanonicalEvidence],
        score_map: Dict[str, float],
        default_rel: float,
    ) -> Optional[List[ClaimVerificationResult]]:
        ev_blocks = []
        image_paths = []
        seen_imgs = set()
        ev_map = {e.evidence_id: e for e in evidence}

        for ev in evidence:
            cap = f"\nCaption: {ev.caption}" if ev.caption else ""
            ev_blocks.append(
                f"[{ev.evidence_id}] (Page {ev.page}, Modality: {ev.modality.value}){cap}\n{ev.content[:1200]}"
            )
            if (
                ev.modality in (ModalityType.IMAGE, ModalityType.CAPTION)
                and ev.source_path
                and Path(ev.source_path).is_file()
                and ev.source_path not in seen_imgs
            ):
                image_paths.append(ev.source_path)
                seen_imgs.add(ev.source_path)

        claims_block = "\n".join(
            f"- {c.claim_id} (modality={c.target_modality.value if c.target_modality else 'text'}, ref={c.primary_source_ref}): {c.claim_text}"
            for c in claims
        )

        prompt = (
            "Verify every atomic claim strictly against the provided multimodal evidence (and attached figure images).\n"
            "Assign each claim a status:\n"
            '- "SUPPORTED": evidence directly states, depicts, or logically entails the claim and no evidence contradicts it.\n'
            '- "CONTRADICTED": evidence (including another modality) directly contradicts a fact or number in the claim.\n'
            '- "INSUFFICIENT": partial/related context exists, but key details, qualifiers, or numbers are missing.\n'
            '- "UNSUPPORTED": no corroborating evidence exists in the retrieved pool.\n\n'
            "Also classify `support_type`:\n"
            '- "direct_text": explicitly stated in retrieved text or table.\n'
            '- "direct_visual": directly shown in an attached figure image, label, or figure description.\n'
            '- "cross_modal": directly corroborated by both text/table and figure evidence.\n'
            '- "inferred": requires indirect reasoning or synthesis beyond explicit statements.\n'
            '- "none": when status is CONTRADICTED, INSUFFICIENT, or UNSUPPORTED.\n\n'
            "Return JSON:\n"
            '{"results": [{"claim_id": "...", "status": "SUPPORTED"|"CONTRADICTED"|"INSUFFICIENT"|"UNSUPPORTED", '
            '"support_type": "direct_text"|"direct_visual"|"cross_modal"|"inferred"|"none", '
            '"supporting_evidence": ["ev_id"], "contradicting_evidence": ["ev_id"], "coverage": 0.0-1.0, "rationale": "..."}]}\n\n'
            f"CLAIMS:\n{claims_block}\n\n"
            "EVIDENCE:\n" + "\n\n".join(ev_blocks)
        )

        parsed, usage = self.llm_client.generate_json(
            prompt=prompt,
            system_prompt="You are a rigorous cross-modal fact verifier. Output valid JSON only.",
            image_paths=image_paths[:4],
            temperature=0.0,
        )
        self.last_token_usage.add(usage)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("results"), list):
            return None

        by_id: Dict[str, ClaimVerificationResult] = {}
        for item in parsed["results"]:
            if not isinstance(item, dict) or not item.get("claim_id"):
                continue
            cid = str(item["claim_id"])
            status_raw = str(item.get("status", "UNSUPPORTED")).upper()
            try:
                status = VerificationStatus(status_raw)
            except ValueError:
                status = VerificationStatus.UNSUPPORTED

            supp = [str(eid) for eid in (item.get("supporting_evidence") or []) if str(eid) in ev_map]
            contra = [str(eid) for eid in (item.get("contradicting_evidence") or []) if str(eid) in ev_map]
            try:
                cov = min(1.0, max(0.0, float(item.get("coverage", 0.5))))
            except (TypeError, ValueError):
                cov = 0.5

            s_type = self._infer_support_type_from_evidence(
                status=status,
                supporting_ids=supp,
                ev_map=ev_map,
                raw_support_type=item.get("support_type"),
            )
            c_conf = compute_claim_confidence(
                status=status,
                coverage=cov,
                support_type=s_type,
                supporting_evidence=supp,
                contradicting_evidence=contra,
                evidence_score_map=score_map,
                default_relevance=default_rel,
            )

            by_id[cid] = ClaimVerificationResult(
                claim_id=cid,
                status=status,
                supporting_evidence=supp,
                contradicting_evidence=contra,
                coverage=round(cov, 3),
                support_type=s_type,
                confidence=c_conf,
                rationale=str(item.get("rationale") or "")[:300] or None,
            )

        ordered: List[ClaimVerificationResult] = []
        for c in claims:
            if c.claim_id in by_id:
                ordered.append(by_id[c.claim_id])
            else:
                ordered.append(self._verify_single_claim_heuristic(c, evidence, score_map, default_rel))
        return ordered

    def _verify_single_claim_heuristic(
        self,
        claim: AtomicClaim,
        evidence: List[CanonicalEvidence],
        score_map: Optional[Dict[str, float]] = None,
        default_rel: float = 0.75,
    ) -> ClaimVerificationResult:
        """Deterministic fallback verification using entity/unit/number checks."""
        if not evidence:
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                status=VerificationStatus.UNSUPPORTED,
                supporting_evidence=[],
                contradicting_evidence=[],
                coverage=0.0,
                support_type=SupportType.NONE,
                confidence=0.0,
                rationale="No evidence units provided for verification.",
            )

        supporting_ids: List[str] = []
        contradicting_ids: List[str] = []

        claim_tokens = self._tokenize(claim.claim_text)
        claim_numbers = self._extract_numbers(claim.claim_text)
        claim_unit_nums = self._extract_numbers_with_units(claim.claim_text)
        claim_metrics = self._extract_metric_anchors(claim.claim_text)

        best_coverage = 0.0
        primary_ref = getattr(claim, "primary_source_ref", None)
        ev_map = {e.evidence_id: e for e in evidence}

        for ev in evidence:
            ev_text = f"{ev.caption or ''} {ev.content}".strip()
            ev_tokens = self._tokenize(ev_text)
            ev_numbers = self._extract_numbers(ev_text)
            ev_unit_nums = self._extract_numbers_with_units(ev_text)
            ev_metrics = self._extract_metric_anchors(ev_text)

            overlap_tokens = claim_tokens.intersection(ev_tokens)
            overlap_count = len(overlap_tokens)
            coverage = overlap_count / max(len(claim_tokens), 1)
            if coverage > best_coverage:
                best_coverage = coverage

            common_metrics = claim_metrics.intersection(ev_metrics)
            is_same_topic = bool(common_metrics) or coverage >= 0.35 or ev.evidence_id == primary_ref
            has_numerical_conflict = False

            if claim_unit_nums and ev_unit_nums:
                for c_val, c_unit in claim_unit_nums:
                    ev_has_c_val = any(e_unit == c_unit and abs(c_val - e_val) <= 0.01 for e_val, e_unit in ev_unit_nums)
                    if ev_has_c_val:
                        if is_same_topic or (overlap_count >= 1 and coverage >= 0.15):
                            supporting_ids.append(ev.evidence_id)
                    else:
                        ev_has_diff_val = any(e_unit == c_unit and abs(c_val - e_val) > 0.01 for e_val, e_unit in ev_unit_nums)
                        if ev_has_diff_val and is_same_topic and coverage >= 0.40:
                            has_numerical_conflict = True
                            contradicting_ids.append(ev.evidence_id)
            elif claim_numbers and ev_numbers and not claim_unit_nums:
                if claim_numbers.issubset(ev_numbers):
                    if coverage >= 0.20 or ev.evidence_id == primary_ref:
                        supporting_ids.append(ev.evidence_id)
                elif common_metrics and is_same_topic and coverage >= 0.45:
                    unmatched_claim_nums = claim_numbers - ev_numbers
                    unmatched_ev_nums = ev_numbers - claim_numbers
                    if unmatched_claim_nums and unmatched_ev_nums:
                        has_numerical_conflict = True
                        contradicting_ids.append(ev.evidence_id)

            if not has_numerical_conflict and not (claim_unit_nums and ev_unit_nums):
                if claim_numbers:
                    if claim_numbers.issubset(ev_numbers) and (coverage >= 0.20 or ev.evidence_id == primary_ref):
                        supporting_ids.append(ev.evidence_id)
                    elif coverage >= 0.50:
                        supporting_ids.append(ev.evidence_id)
                else:
                    if coverage >= 0.30 or (ev.evidence_id == primary_ref and coverage >= 0.15):
                        supporting_ids.append(ev.evidence_id)

        supporting_ids = list(dict.fromkeys(supporting_ids))
        contradicting_ids = list(dict.fromkeys(contradicting_ids))

        if contradicting_ids and not supporting_ids:
            status = VerificationStatus.CONTRADICTED
            rationale = f"Contradicted by {len(contradicting_ids)} evidence sources reporting conflicting numerical values ({', '.join(contradicting_ids[:2])})."
        elif contradicting_ids and supporting_ids:
            has_direct_metric_conflict = any(
                bool(claim_metrics.intersection(self._extract_metric_anchors(ev_map[cid].content)))
                for cid in contradicting_ids if cid in ev_map
            )
            if has_direct_metric_conflict:
                status = VerificationStatus.CONTRADICTED
                rationale = f"Cross-source contradiction detected: supported by {', '.join(supporting_ids[:2])} but contradicted by {', '.join(contradicting_ids[:2])}."
            else:
                status = VerificationStatus.SUPPORTED
                rationale = f"Supported by {len(supporting_ids)} evidence units ({', '.join(supporting_ids[:3])})."
        elif supporting_ids:
            status = VerificationStatus.SUPPORTED
            rationale = f"Supported by {len(supporting_ids)} evidence units ({', '.join(supporting_ids[:3])})."
        elif best_coverage < self.sufficiency_threshold and best_coverage >= 0.20:
            status = VerificationStatus.INSUFFICIENT
            rationale = f"Partial context found (coverage: {best_coverage:.2f} < threshold {self.sufficiency_threshold})."
        else:
            status = VerificationStatus.UNSUPPORTED
            rationale = f"No corroborating evidence found in retrieved chunks (coverage: {best_coverage:.2f})."

        s_type = self._infer_support_type_from_evidence(
            status=status,
            supporting_ids=supporting_ids,
            ev_map=ev_map,
        )
        c_conf = compute_claim_confidence(
            status=status,
            coverage=best_coverage,
            support_type=s_type,
            supporting_evidence=supporting_ids,
            contradicting_evidence=contradicting_ids,
            evidence_score_map=score_map,
            default_relevance=default_rel,
        )

        return ClaimVerificationResult(
            claim_id=claim.claim_id,
            status=status,
            supporting_evidence=supporting_ids,
            contradicting_evidence=contradicting_ids,
            coverage=round(best_coverage, 3),
            support_type=s_type,
            confidence=c_conf,
            rationale=rationale,
        )

    def _extract_numbers_with_units(self, text: str) -> List[tuple[float, str]]:
        extracted: List[tuple[float, str]] = []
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
        for m in re.findall(r"(\d+(?:\.\d+)?)\s*(?:tokens/s|tokens\s*per\s*second)", text, re.IGNORECASE):
            try:
                extracted.append((float(m), "TOKENS_PER_SEC"))
            except ValueError:
                pass
        return extracted

    def _extract_metric_anchors(self, text: str) -> Set[str]:
        metrics = {
            "revenue", "profit", "margin", "growth", "subscriptions", "cost", "income",
            "sales", "throughput", "latency", "accuracy", "parameters", "params", "rank",
            "layers", "bleu", "rouge", "f1", "perplexity", "score", "tokens", "tokens/s",
            "precision", "recall", "mrr", "loss", "auc", "flops",
            "fy2023", "fy2024", "fy23", "fy24", "q1", "q2", "q3", "q4",
        }
        words = re.findall(r"[a-zA-Z0-9_\-\$]+", text.lower())
        return {w for w in words if w in metrics or w.endswith("%") or w.startswith("$")}

    def _tokenize(self, text: str) -> Set[str]:
        stopwords = {
            "the", "a", "an", "is", "was", "are", "were", "and", "or", "in", "on", "at",
            "to", "for", "with", "by", "of", "from", "that", "this", "it", "as", "be",
            "shows", "recorded", "based", "according", "page", "pages", "table", "tables",
            "figure", "figures", "furthermore", "also", "section", "sections", "shown",
            "demonstrates", "indicates", "records", "reported", "using", "into", "which",
            "our", "we", "they", "their", "have", "has", "had", "can", "could", "would",
        }
        words = re.findall(r"[a-zA-Z0-9_\-]+", text.lower())
        return {w for w in words if len(w) > 2 and w not in stopwords}

    def _extract_numbers(self, text: str) -> Set[str]:
        cleaned = re.sub(r"\b(?:page|p\.|figure|fig\.|table|tab\.|section|sec\.)\s*\d+\b", "", text, flags=re.IGNORECASE)
        cleaned = re.sub(r"\[[a-zA-Z0-9_\-]+\]", "", cleaned)
        return set(re.findall(r"\d+(?:\.\d+)?", cleaned))
