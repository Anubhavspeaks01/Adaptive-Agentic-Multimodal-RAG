"""Query Planning and Modality Constraint Routing (Milestone 3).

Combines LLM-based structured query decomposition and modality routing (via Gemini)
with deterministic regex extraction for page/table/figure anchors and offline fallback.
"""

import logging
import re
from typing import Dict, List, Optional
from agent.base import AgentPlanner, QueryPlan, ReRetrievalAction
from generation.llm_client import MultimodalLLMClient, TokenUsage
from ingestion.schemas import ModalityType
from verification.base import ClaimVerificationResult, CrossModalConflict, VerificationStatus

logger = logging.getLogger(__name__)


class QueryPlanner(AgentPlanner):
    """Compiles structured query plans with adaptive modality routing and sub-query decomposition."""

    def __init__(self, llm_client: Optional[MultimodalLLMClient] = None, model_name: Optional[str] = None):
        self.llm_client = llm_client or MultimodalLLMClient(model_name=model_name)
        self.last_token_usage = TokenUsage()

    def create_plan(self, query: str) -> QueryPlan:
        """Analyze query to identify required modalities, target pages/elements, and sub-queries."""
        query_clean = query.strip()
        self.last_token_usage = TokenUsage()
        if not query_clean:
            return QueryPlan(raw_query="")

        # Deterministic anchors (always reliable for explicit references)
        det_modalities = self._detect_required_modalities(query_clean)
        det_entities = self._extract_entities(query_clean)
        target_pages = self._extract_page_numbers(query_clean)
        target_figures = self._extract_figure_references(query_clean)
        target_tables = self._extract_table_references(query_clean)
        det_intent = self._classify_reasoning_intent(query_clean)
        det_sub_queries = self._decompose_sub_queries(
            query_clean, det_modalities, target_figures, target_tables
        )

        # Try LLM structured query planning if API is available
        if self.llm_client.is_available:
            llm_plan = self._plan_with_llm(query_clean)
            if llm_plan is not None:
                # Merge deterministic anchors with LLM plan so explicit refs are never dropped
                merged_mods = list(dict.fromkeys(llm_plan.required_modalities + det_modalities))
                merged_entities = list(dict.fromkeys(llm_plan.target_entities + det_entities))
                merged_pages = sorted(list(set((llm_plan.target_pages or []) + target_pages))) or None
                merged_figs = list(dict.fromkeys((llm_plan.target_figures or []) + target_figures)) or None
                merged_tbls = list(dict.fromkeys((llm_plan.target_tables or []) + target_tables)) or None

                sub_qs = llm_plan.sub_queries or det_sub_queries
                return QueryPlan(
                    raw_query=query_clean,
                    required_modalities=merged_mods or [ModalityType.TEXT],
                    target_entities=merged_entities,
                    target_pages=merged_pages,
                    target_figures=merged_figs,
                    target_tables=merged_tbls,
                    sub_queries=sub_qs[:4],
                    sub_query_modalities=llm_plan.sub_query_modalities,
                    reasoning_intent=llm_plan.reasoning_intent or det_intent,
                )

        return QueryPlan(
            raw_query=query_clean,
            required_modalities=det_modalities,
            target_entities=det_entities,
            target_pages=target_pages if target_pages else None,
            target_figures=target_figures if target_figures else None,
            target_tables=target_tables if target_tables else None,
            sub_queries=det_sub_queries,
            reasoning_intent=det_intent,
        )

    def _plan_with_llm(self, query: str) -> Optional[QueryPlan]:
        prompt = (
            "Analyze the user query for a Multimodal Document RAG system containing text chunks, "
            "tables, figure images, and figure captions.\n"
            "Return a JSON object with:\n"
            '  "reasoning_intent": one of ["factual_lookup", "cross_modal_comparison", "visual_trend_analysis", "numerical_computation", "causal_explanatory", "multi_hop"],\n'
            '  "required_modalities": subset of ["text", "table", "image", "caption"],\n'
            '  "target_entities": list of key domain terms, model names, metrics, or periods,\n'
            '  "target_pages": list of integer page numbers explicitly mentioned (or []),\n'
            '  "target_figures": list like ["Figure 1"] if mentioned (or []),\n'
            '  "target_tables": list like ["Table 2"] if mentioned (or []),\n'
            '  "sub_queries": list of 1 to 3 focused search sub-queries covering all aspects of the question,\n'
            '  "sub_query_modalities": object mapping each sub-query string to a subset of ["text", "table", "image", "caption"].\n\n'
            f"USER QUERY: {query}"
        )
        parsed, usage = self.llm_client.generate_json(
            prompt=prompt,
            system_prompt="You are an expert multimodal query planner. Output valid JSON only.",
            temperature=0.0,
        )
        self.last_token_usage.add(usage)
        if not isinstance(parsed, dict):
            return None

        valid_mods = {m.value: m for m in ModalityType}
        req_mods = [valid_mods[m] for m in parsed.get("required_modalities", []) if m in valid_mods]

        raw_sub_qs = [str(s).strip() for s in parsed.get("sub_queries", []) if str(s).strip()]
        sq_mods: Dict[str, List[ModalityType]] = {}
        raw_map = parsed.get("sub_query_modalities", {})
        if isinstance(raw_map, dict):
            for sq, mlist in raw_map.items():
                if isinstance(mlist, list):
                    sq_mods[str(sq)] = [valid_mods[m] for m in mlist if m in valid_mods]

        pages = []
        for p in parsed.get("target_pages", []) or []:
            try:
                pages.append(int(p))
            except (TypeError, ValueError):
                pass

        return QueryPlan(
            raw_query=query,
            required_modalities=req_mods,
            target_entities=[str(e) for e in parsed.get("target_entities", []) if e],
            target_pages=pages or None,
            target_figures=[str(f) for f in parsed.get("target_figures", []) if f] or None,
            target_tables=[str(t) for t in parsed.get("target_tables", []) if t] or None,
            sub_queries=raw_sub_qs,
            sub_query_modalities=sq_mods,
            reasoning_intent=parsed.get("reasoning_intent"),
        )

    def plan_re_retrieval(
        self,
        failures: List[ClaimVerificationResult],
        conflicts: List[CrossModalConflict],
        iteration: int,
    ) -> Optional[ReRetrievalAction]:
        """Diagnose failures and generate targeted query expansion and modality adjustments."""
        if not failures and not conflicts:
            return None

        target_modalities: List[ModalityType] = []
        rationales: List[str] = []
        expanded_keywords: List[str] = []

        if conflicts:
            for conflict in conflicts:
                rationales.append(f"Conflict between {conflict.modality_a} and {conflict.modality_b}: {conflict.description}")
                if conflict.modality_a not in target_modalities:
                    target_modalities.append(conflict.modality_a)
                if conflict.modality_b not in target_modalities:
                    target_modalities.append(conflict.modality_b)
                expanded_keywords.extend(["footnote", "notes", "definition", "methodology", "appendix"])

        if failures:
            for fail in failures:
                if fail.status in [VerificationStatus.CONTRADICTED, VerificationStatus.INSUFFICIENT, VerificationStatus.UNSUPPORTED]:
                    rationales.append(f"Claim '{fail.claim_id}' was {fail.status.value}: {fail.rationale or 'Evidence mismatch'}")
                    words = [w for w in re.findall(r"[a-zA-Z0-9_\-]+", (fail.rationale or "").lower()) if len(w) > 3]
                    useful = [w for w in words if w not in {"evidence", "sources", "reporting", "conflicting", "numerical", "values", "units", "coverage", "threshold", "context"}]
                    if useful:
                        expanded_keywords.extend(useful[:2])
                    else:
                        expanded_keywords.extend(["details", "evidence", "context"])

        if not target_modalities:
            target_modalities = [ModalityType.TEXT, ModalityType.TABLE, ModalityType.IMAGE, ModalityType.CAPTION]

        action_type = "cross_modal_reconciliation" if conflicts else "query_expansion_search"
        rationale_str = " | ".join(rationales) if rationales else "Secondary search to resolve unverified claims."
        keywords_str = " ".join(list(dict.fromkeys(expanded_keywords))[:4])

        return ReRetrievalAction(
            action_type=action_type,
            expanded_query=keywords_str.strip(),
            target_modalities=target_modalities,
            target_pages=None,
            target_elements=None,
            rationale=rationale_str,
            iteration=iteration,
        )

    def _detect_required_modalities(self, query: str) -> List[ModalityType]:
        q = query.lower()
        mods = set()

        table_keywords = ["table", "tabular", "row", "column", "growth rate", "percentage", "%", "$", "revenue", "cost", "metrics", "benchmark", "accuracy", "bleu", "rouge", "f1", "throughput"]
        image_keywords = ["figure", "chart", "plot", "graph", "diagram", "image", "visual", "trend", "bar chart", "line chart", "heatmap", "architecture", "curve"]
        text_keywords = ["explain", "why", "how", "describe", "summary", "conclusion", "introduction", "section", "paragraph", "author", "method", "overview", "what is", "define"]

        if any(k in q for k in table_keywords):
            mods.add(ModalityType.TABLE)
        if any(k in q for k in image_keywords):
            mods.add(ModalityType.IMAGE)
            mods.add(ModalityType.CAPTION)
        if any(k in q for k in text_keywords) or len(mods) == 0:
            mods.add(ModalityType.TEXT)

        if not mods:
            return [ModalityType.TEXT, ModalityType.TABLE, ModalityType.IMAGE]
        return list(mods)

    def _extract_entities(self, query: str) -> List[str]:
        entities = []
        patterns = [
            r"\bFY\d{2,4}\b",
            r"\bQ[1-4]\b",
            r"\b20\d{2}\b",
            r"\b(?:LoRA|Transformer|GPT-4|GPT-3|Claude|Gemini|SigLIP|BGE|ResNet|BERT|LLaMA|Qwen)\b",
            r"\b(?:revenue|margin|ebitda|income|accuracy|latency|throughput|bleu|rouge)\b",
        ]
        for pat in patterns:
            entities.extend(re.findall(pat, query, re.IGNORECASE))

        cap_words = re.findall(r"\b[A-Z][a-zA-Z0-9_\-]{2,}\b", query)
        for w in cap_words:
            if w.lower() not in ["what", "where", "when", "which", "compare", "show", "figure", "table", "page"]:
                entities.append(w)

        return list(dict.fromkeys(entities))

    def _extract_page_numbers(self, query: str) -> List[int]:
        return [int(m) for m in re.findall(r"(?:page|p\.)\s*(\d+)", query, re.IGNORECASE)]

    def _extract_figure_references(self, query: str) -> List[str]:
        return [f"Figure {m}" for m in re.findall(r"(?:figure|fig\.|chart|plot)\s*(\d+)", query, re.IGNORECASE)]

    def _extract_table_references(self, query: str) -> List[str]:
        return [f"Table {m}" for m in re.findall(r"(?:table|tab\.)\s*(\d+)", query, re.IGNORECASE)]

    def _classify_reasoning_intent(self, query: str) -> str:
        q = query.lower()
        if any(w in q for w in ["compare", "difference", "discrepancy", "match", "versus", "vs", "align"]):
            return "cross_modal_comparison"
        elif any(w in q for w in ["trend", "increase", "decrease", "growth", "curve", "trajectory"]):
            return "visual_trend_analysis"
        elif any(w in q for w in ["total", "sum", "average", "percentage", "ratio", "calculate"]):
            return "numerical_computation"
        elif any(w in q for w in ["how", "why", "architecture", "mechanism", "workflow"]):
            return "causal_explanatory"
        return "factual_lookup"

    def _decompose_sub_queries(
        self,
        query: str,
        modalities: List[ModalityType],
        target_figures: List[str],
        target_tables: List[str],
    ) -> List[str]:
        sub_queries = []
        q = query.strip()

        if any(w in q.lower() for w in ["compare", "match", "versus", "vs", "and does it"]):
            if target_tables or ModalityType.TABLE in modalities:
                sub_queries.append(f"Table and tabular metrics for: {q}")
            if target_figures or ModalityType.IMAGE in modalities or ModalityType.CAPTION in modalities:
                sub_queries.append(f"Figure visual chart data and captions for: {q}")
            if ModalityType.TEXT in modalities:
                sub_queries.append(f"Textual description and background context for: {q}")
        else:
            sub_queries.append(q)

        return sub_queries if sub_queries else [q]
