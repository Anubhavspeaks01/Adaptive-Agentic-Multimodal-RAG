"""Query Planning and Modality Constraint Routing (Milestone 3).

Analyzes user questions, extracts target entities, determines required modalities
(Text, Table, Image, Caption), and compiles structured multi-hop search plans.
"""

import logging
import re
from typing import List, Optional
from ingestion.schemas import ModalityType
from agent.base import AgentPlanner, QueryPlan, ReRetrievalAction
from verification.base import ClaimVerificationResult, CrossModalConflict, VerificationStatus

logger = logging.getLogger(__name__)


class QueryPlanner(AgentPlanner):
    """Compiles structured query plans with modality routing and sub-query decomposition."""

    def __init__(self, llm_client=None, model_name: str = "gpt-4o"):
        self.llm_client = llm_client
        self.model_name = model_name

    def create_plan(self, query: str) -> QueryPlan:
        """Analyze query to identify required modalities, target pages/elements, and sub-queries."""
        query_clean = query.strip()
        if not query_clean:
            return QueryPlan(raw_query="")

        # 1. Modality detection heuristics
        required_modalities = self._detect_required_modalities(query_clean)

        # 2. Target entities and keywords
        target_entities = self._extract_entities(query_clean)

        # 3. Target pages and figures/tables extraction
        target_pages = self._extract_page_numbers(query_clean)
        target_figures = self._extract_figure_references(query_clean)
        target_tables = self._extract_table_references(query_clean)

        # 4. Sub-query decomposition
        sub_queries = self._decompose_sub_queries(
            query_clean,
            required_modalities,
            target_figures,
            target_tables,
        )

        # 5. Reasoning intent classification
        intent = self._classify_reasoning_intent(query_clean)

        return QueryPlan(
            raw_query=query_clean,
            required_modalities=required_modalities,
            target_entities=target_entities,
            target_pages=target_pages if target_pages else None,
            target_figures=target_figures if target_figures else None,
            target_tables=target_tables if target_tables else None,
            sub_queries=sub_queries,
            reasoning_intent=intent,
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

        # Determine target modalities and rationale
        target_modalities: List[ModalityType] = []
        rationales: List[str] = []
        expanded_keywords: List[str] = []
        target_pages: List[int] = []

        if conflicts:
            for conflict in conflicts:
                rationales.append(f"Conflict between {conflict.modality_a} and {conflict.modality_b}: {conflict.description}")
                if conflict.modality_a not in target_modalities:
                    target_modalities.append(conflict.modality_a)
                if conflict.modality_b not in target_modalities:
                    target_modalities.append(conflict.modality_b)
                # Suggest searching footnotes, definitions, or constant currency adjustments
                expanded_keywords.extend(["constant currency", "footnote", "notes", "definition", "adjusted", "appendix"])

        if failures:
            for fail in failures:
                if fail.status in [VerificationStatus.CONTRADICTED, VerificationStatus.INSUFFICIENT, VerificationStatus.UNSUPPORTED]:
                    rationales.append(f"Claim '{fail.claim_id}' was {fail.status.value}: {fail.rationale or 'Evidence mismatch'}")
                    expanded_keywords.append(f"claim_{fail.claim_id}")

        if not target_modalities:
            target_modalities = [ModalityType.TEXT, ModalityType.TABLE, ModalityType.IMAGE, ModalityType.CAPTION]

        action_type = "cross_modal_reconciliation" if conflicts else "query_expansion_search"
        rationale_str = " | ".join(rationales) if rationales else "Secondary search to resolve unverified claims."
        
        # Build expanded query string
        keywords_str = " ".join(list(set(expanded_keywords))[:4])
        expanded_query = f"{keywords_str} details notes adjustments".strip()

        return ReRetrievalAction(
            action_type=action_type,
            expanded_query=expanded_query,
            target_modalities=target_modalities,
            target_pages=target_pages if target_pages else None,
            target_elements=None,
            rationale=rationale_str,
            iteration=iteration,
        )

    def _detect_required_modalities(self, query: str) -> List[ModalityType]:
        """Identify which modalities are relevant based on query vocabulary."""
        q = query.lower()
        mods = set()

        table_keywords = ["table", "tabular", "row", "column", "growth rate", "percentage", "%", "$", "revenue", "cost", "metrics", "benchmark", "accuracy", "bleu", "rouge", "f1"]
        image_keywords = ["figure", "chart", "plot", "graph", "diagram", "image", "visual", "trend", "bar chart", "line chart", "heatmap", "architecture", "curve"]
        text_keywords = ["explain", "why", "how", "describe", "summary", "conclusion", "introduction", "section", "paragraph", "author", "method", "overview", "what is", "define"]

        if any(k in q for k in table_keywords):
            mods.add(ModalityType.TABLE)
        if any(k in q for k in image_keywords):
            mods.add(ModalityType.IMAGE)
            mods.add(ModalityType.CAPTION)
        if any(k in q for k in text_keywords) or len(mods) == 0:
            mods.add(ModalityType.TEXT)

        # Default fallback
        if not mods:
            return [ModalityType.TEXT, ModalityType.TABLE, ModalityType.IMAGE]
        return list(mods)

    def _extract_entities(self, query: str) -> List[str]:
        """Extract key noun phrases, fiscal identifiers, and model names."""
        entities = []
        # Match FYxx or Qx or years
        patterns = [
            r"\bFY\d{2,4}\b",
            r"\bQ[1-4]\b",
            r"\b20\d{2}\b",
            r"\b(?:LoRA|Transformer|GPT-4|Claude|SigLIP|BGE|ResNet|BERT|LLaMA|Qwen)\b",
            r"\b(?:revenue|margin|ebitda|income|accuracy|latency|throughput)\b",
        ]
        for pat in patterns:
            matches = re.findall(pat, query, re.IGNORECASE)
            entities.extend(matches)
        
        # Add capitalized sequences
        cap_words = re.findall(r"\b[A-Z][a-zA-Z0-9_\-]{2,}\b", query)
        for w in cap_words:
            if w.lower() not in ["what", "where", "when", "which", "compare", "show", "figure", "table", "page"]:
                entities.append(w)

        return list(dict.fromkeys(entities))

    def _extract_page_numbers(self, query: str) -> List[int]:
        """Extract page numbers like 'page 8', 'p. 12', 'pages 3-5'."""
        pages = []
        matches = re.findall(r"(?:page|p\.)\s*(\d+)", query, re.IGNORECASE)
        for m in matches:
            pages.append(int(m))
        return pages

    def _extract_figure_references(self, query: str) -> List[str]:
        """Extract figure tags like 'Figure 3', 'Fig. 2', 'chart 1'."""
        figs = []
        matches = re.findall(r"(?:figure|fig\.|chart|plot)\s*(\d+)", query, re.IGNORECASE)
        for m in matches:
            figs.append(f"Figure {m}")
        return figs

    def _extract_table_references(self, query: str) -> List[str]:
        """Extract table tags like 'Table 4', 'Tab. 1'."""
        tbls = []
        matches = re.findall(r"(?:table|tab\.)\s*(\d+)", query, re.IGNORECASE)
        for m in matches:
            tbls.append(f"Table {m}")
        return tbls

    def _classify_reasoning_intent(self, query: str) -> str:
        """Classify the reasoning requirement of the query."""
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
        """Decompose compound query into targeted modality sub-queries."""
        sub_queries = []
        q = query.strip()

        # If comparing or compound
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
