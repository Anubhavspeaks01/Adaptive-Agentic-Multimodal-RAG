"""Agent Service coordinating Query Planning, LangGraph Execution, and Benchmark Suite."""

from typing import Any, Dict, List, Optional
from agent.graph import MultimodalAgent
from agent.planner import QueryPlanner
from backend.services.retrieval_service import get_retrieval_service
from benchmarks.run_evals import BenchmarkEvaluator
from generation.vlm import GroundedVisionLanguageModel
from verification.abstention import SelectiveAbstentionEngine
from verification.conflict_detector import CrossModalConflictDetector
from verification.decomposer import AtomicClaimDecomposer
from verification.scoring import EvidenceScorer
from verification.verifier import CrossModalEvidenceVerifier


class AgentService:
    """Singleton service providing full agentic verification and baseline/ablation execution."""

    def __init__(self):
        self.retrieval_service = get_retrieval_service()
        self.agent = MultimodalAgent(retrieval_service=self.retrieval_service)
        self.planner = QueryPlanner(llm_client=self.agent.llm_client)
        self.vlm = GroundedVisionLanguageModel(llm_client=self.agent.llm_client)
        self.decomposer = AtomicClaimDecomposer(llm_client=self.agent.llm_client)
        self.verifier = CrossModalEvidenceVerifier(llm_client=self.agent.llm_client)
        self.conflict_detector = CrossModalConflictDetector(llm_client=self.agent.llm_client)
        self.scorer = EvidenceScorer()
        self.abstention_engine = SelectiveAbstentionEngine()
        self.evaluator = BenchmarkEvaluator()

    def ask(
        self,
        query: str,
        document_id: Optional[str] = None,
        baseline_mode: str = "proposed",
        raw_context_evidence: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        """Execute question answering with agentic verification, baselines, or ablation modes.

        Supported `baseline_mode` values:
        - `vlm_only`: B1 — Direct Gemini VLM without retrieval
        - `text_rag`: B2 — Text-only Naive RAG (dense text only, no reranker, no agent loop)
        - `standard_mm_rag`: B3 — Standard Multimodal RAG (hybrid + visual + reranker, single pass)
        - `proposed`: B4 — Full Adaptive Agentic MM-RAG (Ours)
        - `ablation_no_reranker`: Ours w/o Cross-Encoder Reranker
        - `ablation_no_bm25`: Ours w/o Hybrid BM25 (Dense-only)
        - `ablation_no_visual`: Ours w/o Visual/VLM image grounding
        - `ablation_no_crag_verify`: Ours w/o CRAG Grader & Self-Verification Loop
        """
        if baseline_mode == "vlm_only":
            # B1: VLM-Only (no retrieval; optional raw page context if supplied by benchmark)
            if raw_context_evidence:
                cand = self.vlm.generate_candidate_answer(
                    query, raw_context_evidence, include_images=True, decompose_claims=False
                )
            elif self.vlm.llm_client.is_available:
                resp = self.vlm.llm_client.generate(
                    prompt=f"Answer the following question directly from your knowledge:\n{query}",
                    system_prompt="You are a helpful AI assistant. Be concise and factual.",
                )
                ans_txt = resp.text if resp else f"No retrieval performed for: {query}"
                usage = resp.usage.to_dict() if resp else {}
                return {
                    "query": query,
                    "answer": ans_txt,
                    "status": "UNSUPPORTED",
                    "confidence": 0.25,
                    "claims": [],
                    "evidence": [],
                    "detected_conflicts": [],
                    "iterations_used": 1,
                    "abstained": False,
                    "metadata": {"baseline": "vlm_only", "token_usage": usage},
                }
            else:
                cand = self.vlm.generate_candidate_answer(query, [], decompose_claims=False)

            return {
                "query": query,
                "answer": cand.answer_text,
                "status": "UNSUPPORTED",
                "confidence": 0.2,
                "claims": [],
                "evidence": raw_context_evidence or [],
                "detected_conflicts": [],
                "iterations_used": 1,
                "abstained": False,
                "metadata": {"baseline": "vlm_only", "token_usage": cand.token_usage},
            }

        elif baseline_mode == "text_rag":
            # B2: Text-Only Naive RAG (dense text only, no BM25, no reranker)
            results = self.retrieval_service.retrieve(
                query=query,
                document_id=document_id,
                modalities=["text"],
                top_k=5,
                use_bm25=False,
                use_visual=False,
                use_reranker=False,
            )
            ev = [item for item, _ in results]
            cand = self.vlm.generate_candidate_answer(
                query, ev, include_images=False, decompose_claims=False
            )
            return {
                "query": query,
                "answer": cand.answer_text,
                "status": "SUPPORTED" if ev else "INSUFFICIENT",
                "confidence": 0.6 if ev else 0.0,
                "claims": [],
                "evidence": ev,
                "detected_conflicts": [],
                "iterations_used": 1,
                "abstained": False if ev else True,
                "metadata": {"baseline": "text_rag", "token_usage": cand.token_usage},
            }

        elif baseline_mode == "standard_mm_rag":
            # B3: Standard Multimodal RAG (single-pass hybrid + visual + reranker, no agent loop)
            results = self.retrieval_service.retrieve(
                query=query,
                document_id=document_id,
                top_k=5,
                use_bm25=True,
                use_visual=True,
                use_reranker=True,
            )
            ev = [item for item, _ in results]
            cand = self.vlm.generate_candidate_answer(
                query, ev, include_images=True, decompose_claims=False
            )
            return {
                "query": query,
                "answer": cand.answer_text,
                "status": "SUPPORTED" if ev else "INSUFFICIENT",
                "confidence": 0.75 if ev else 0.0,
                "claims": [],
                "evidence": ev,
                "detected_conflicts": [],
                "iterations_used": 1,
                "abstained": False if ev else True,
                "metadata": {"baseline": "standard_mm_rag", "token_usage": cand.token_usage},
            }

        # Ablation and Proposed Full Agentic Modes
        ablation_kwargs: Dict[str, Any] = {
            "use_planner": True,
            "use_bm25": True,
            "use_visual": True,
            "use_reranker": None,
            "use_crag": True,
            "use_verification_loop": True,
        }
        if baseline_mode == "ablation_no_reranker":
            ablation_kwargs["use_reranker"] = False
        elif baseline_mode == "ablation_no_bm25":
            ablation_kwargs["use_bm25"] = False
        elif baseline_mode == "ablation_no_visual":
            ablation_kwargs["use_visual"] = False
        elif baseline_mode == "ablation_no_crag_verify":
            ablation_kwargs["use_crag"] = False
            ablation_kwargs["use_verification_loop"] = False

        state = self.agent.run(query=query, document_id=document_id, **ablation_kwargs)

        status_val = state.get("overall_status")
        return {
            "query": query,
            "answer": state.get("final_answer", ""),
            "status": status_val.value if hasattr(status_val, "value") else str(status_val),
            "confidence": state.get("vcs_score", 0.0),
            "claims": state.get("claim_results", []),
            "evidence": state.get("evidence", []),
            "detected_conflicts": state.get("conflicts", []),
            "iterations_used": state.get("iteration", 1),
            "abstained": state.get("abstained", False),
            "metadata": {
                "baseline": baseline_mode,
                "plan": state.get("plan").model_dump() if state.get("plan") else {},
                "vcs_breakdown": state.get("vcs_breakdown", {}),
                "warnings": state.get("warnings", []),
                "crag_summary": state.get("crag_summary", ""),
                "token_usage": state.get("token_usage", {}),
                "milestones_active": "1-8 (FULL AGENTIC & VERIFICATION ACTIVE)",
            },
        }

    def plan_query(self, query: str) -> Dict[str, Any]:
        """Compile structured query plan."""
        plan = self.planner.create_plan(query)
        return plan.model_dump()

    def run_benchmark(self) -> Dict[str, Any]:
        """Run benchmark evaluation suite."""
        return self.evaluator.evaluate_all_baselines()


_agent_service: Optional[AgentService] = None


def get_agent_service() -> AgentService:
    global _agent_service
    if _agent_service is None:
        _agent_service = AgentService()
    return _agent_service
