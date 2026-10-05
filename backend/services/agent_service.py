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
    """Singleton service providing full agentic verification operations."""

    def __init__(self):
        self.retrieval_service = get_retrieval_service()
        self.agent = MultimodalAgent(retrieval_service=self.retrieval_service)
        self.planner = QueryPlanner()
        self.vlm = GroundedVisionLanguageModel()
        self.decomposer = AtomicClaimDecomposer()
        self.verifier = CrossModalEvidenceVerifier()
        self.conflict_detector = CrossModalConflictDetector()
        self.scorer = EvidenceScorer()
        self.abstention_engine = SelectiveAbstentionEngine()
        self.evaluator = BenchmarkEvaluator()

    def ask(
        self,
        query: str,
        document_id: Optional[str] = None,
        baseline_mode: str = "proposed",
    ) -> Dict[str, Any]:
        """Execute question answering with agentic verification or baseline comparison."""
        if baseline_mode == "vlm_only":
            cand = self.vlm.generate_candidate_answer(query, [])
            return {
                "query": query,
                "answer": cand.answer_text,
                "status": "UNSUPPORTED",
                "confidence": 0.2,
                "claims": [],
                "evidence": [],
                "detected_conflicts": [],
                "iterations_used": 1,
                "abstained": False,
                "metadata": {"baseline": "vlm_only"},
            }
        elif baseline_mode == "text_rag":
            results = self.retrieval_service.retrieve(query=query, document_id=document_id, modalities=["text"], top_k=5)
            ev = [item for item, _ in results]
            cand = self.vlm.generate_candidate_answer(query, ev)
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
                "metadata": {"baseline": "text_rag"},
            }
        elif baseline_mode == "standard_mm_rag":
            results = self.retrieval_service.retrieve(query=query, document_id=document_id, top_k=5)
            ev = [item for item, _ in results]
            cand = self.vlm.generate_candidate_answer(query, ev)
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
                "metadata": {"baseline": "standard_mm_rag"},
            }

        # Proposed Full Agentic Pipeline (Milestones 1-8)
        state = self.agent.run(query=query, document_id=document_id)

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
                "plan": state.get("plan").model_dump() if state.get("plan") else {},
                "vcs_breakdown": state.get("vcs_breakdown", {}),
                "warnings": state.get("warnings", []),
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
