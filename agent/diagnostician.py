"""Failure Diagnosis and Query Expansion (Milestone 7).

Domain-agnostic LLM-backed failure diagnosis (with deterministic fallback) that analyzes
verification failures, CRAG rejections, and cross-modal discrepancies to formulate targeted
expanded queries, target modalities, and target pages.
"""

import logging
from typing import List, Optional
from agent.base import ReRetrievalAction
from generation.llm_client import MultimodalLLMClient, TokenUsage
from ingestion.schemas import CanonicalEvidence, ModalityType
from verification.base import ClaimVerificationResult, CrossModalConflict, VerificationStatus

logger = logging.getLogger(__name__)


class FailureDiagnostician:
    """Diagnoses verification failures and synthesizes targeted re-retrieval actions."""

    def __init__(self, llm_client: Optional[MultimodalLLMClient] = None):
        self.llm_client = llm_client or MultimodalLLMClient()
        self.last_token_usage = TokenUsage()

    def diagnose(
        self,
        failures: List[ClaimVerificationResult],
        conflicts: List[CrossModalConflict],
        current_query: str,
        iteration: int = 1,
        queries_attempted: Optional[List[str]] = None,
        existing_evidence: Optional[List[CanonicalEvidence]] = None,
    ) -> Optional[ReRetrievalAction]:
        """Diagnose root cause and return an actionable ReRetrievalAction."""
        self.last_token_usage = TokenUsage()
        if not failures and not conflicts:
            return None

        if self.llm_client.is_available:
            llm_action = self._diagnose_with_llm(
                failures=failures,
                conflicts=conflicts,
                current_query=current_query,
                iteration=iteration,
                queries_attempted=queries_attempted or [],
                existing_evidence=existing_evidence or [],
            )
            if llm_action is not None:
                return llm_action

        return self._diagnose_heuristic(failures, conflicts, current_query, iteration)

    def _diagnose_with_llm(
        self,
        failures: List[ClaimVerificationResult],
        conflicts: List[CrossModalConflict],
        current_query: str,
        iteration: int,
        queries_attempted: List[str],
        existing_evidence: List[CanonicalEvidence],
    ) -> Optional[ReRetrievalAction]:
        fail_desc = "\n".join(
            f"- Claim {f.claim_id} [{f.status.value}]: {f.rationale or ''}"
            for f in failures
        ) or "None"
        conf_desc = "\n".join(
            f"- {c.modality_a.value}({c.evidence_id_a}) vs {c.modality_b.value}({c.evidence_id_b}): {c.description}"
            for c in conflicts
        ) or "None"
        seen_pages = sorted({e.page for e in existing_evidence})

        prompt = (
            "A Multimodal RAG pipeline failed verification or found cross-modal conflicts.\n"
            "Diagnose what missing context, table, figure, caption, or footnote is needed, and generate a NEW, "
            "more specific search query (different from previously attempted queries).\n"
            "Return JSON:\n"
            "{\n"
            '  "action_type": "cross_modal_reconciliation"|"targeted_table_lookup"|"figure_inspection"|"query_expansion_search",\n'
            '  "expanded_query": "concise targeted search query",\n'
            '  "target_modalities": subset of ["text", "table", "image", "caption"],\n'
            '  "target_pages": optional list of integer page numbers or [],\n'
            '  "rationale": "brief diagnosis"\n'
            "}\n\n"
            f"ORIGINAL QUERY: {current_query}\n"
            f"PREVIOUSLY ATTEMPTED QUERIES: {queries_attempted}\n"
            f"PAGES ALREADY RETRIEVED: {seen_pages}\n"
            f"FAILED CLAIMS:\n{fail_desc}\n"
            f"CONFLICTS:\n{conf_desc}"
        )

        parsed, usage = self.llm_client.generate_json(
            prompt=prompt,
            system_prompt="You diagnose RAG retrieval gaps and formulate targeted follow-up queries. Output valid JSON only.",
            temperature=0.1,
        )
        self.last_token_usage.add(usage)
        if not isinstance(parsed, dict) or not parsed.get("expanded_query"):
            return None

        valid_mods = {m.value: m for m in ModalityType}
        mods = [valid_mods[m] for m in (parsed.get("target_modalities") or []) if m in valid_mods]
        if not mods:
            mods = [ModalityType.TEXT, ModalityType.TABLE, ModalityType.IMAGE, ModalityType.CAPTION]

        pages: List[int] = []
        for p in parsed.get("target_pages", []) or []:
            try:
                pages.append(int(p))
            except (TypeError, ValueError):
                pass

        return ReRetrievalAction(
            action_type=str(parsed.get("action_type", "diagnostic_expansion")),
            expanded_query=str(parsed["expanded_query"]).strip(),
            target_modalities=mods,
            target_pages=pages or None,
            rationale=str(parsed.get("rationale", "LLM diagnostic query expansion.")),
            iteration=iteration,
        )

    def _diagnose_heuristic(
        self,
        failures: List[ClaimVerificationResult],
        conflicts: List[CrossModalConflict],
        current_query: str,
        iteration: int,
    ) -> ReRetrievalAction:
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
                if is_temporal_shift or is_currency_mismatch:
                    expanded_terms.extend(["notes", "definition", "basis of preparation", "reconciliation"])
                else:
                    expanded_terms.extend(["comparison", "evaluation", "ablation", "table", "notes"])
            elif fail.status in (VerificationStatus.INSUFFICIENT, VerificationStatus.UNSUPPORTED):
                is_missing_footnote = True
                expanded_terms.extend(["appendix", "detail", "table", "figure", "caption"])

        if is_temporal_shift:
            rationale = "Temporal/period shift detected between narrative and visual charts. Expanding query to search adjacent pages and fiscal year definitions."
        elif is_currency_mismatch:
            rationale = "Currency or accounting basis discrepancy detected. Querying for constant currency footnotes."
        elif is_missing_footnote:
            rationale = "Insufficient contextual coverage. Expanding retrieval scope to tables, footnotes, and visual captions."
        else:
            rationale = f"Verification failed with {len(failures)} unverified claims. Expanding query scope."

        if not target_modalities:
            target_modalities = {ModalityType.TEXT, ModalityType.TABLE, ModalityType.IMAGE, ModalityType.CAPTION}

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
