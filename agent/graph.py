"""LangGraph Multi-Agent Orchestration & State Machine (Milestone 7).

Orchestrates the end-to-end adaptive verification workflow:
1. Plan Query (Milestone 3)
2. Hybrid Multimodal Retrieval (Milestone 2 & 4)
3. Grounded Candidate Generation (Milestone 4)
4. Atomic Claim Decomposition (Milestone 5)
5. Cross-Modal Evidence Verification & Conflict Detection (Milestone 6)
6. Agentic Failure Diagnosis & Re-Retrieval Loops (Milestone 7)
7. Evidence Scoring & Selective Abstention (Milestone 8)
"""

import logging
from typing import Any, Dict, List, Optional, TypedDict
from langgraph.graph import END, StateGraph
from agent.base import QueryPlan, ReRetrievalAction
from agent.diagnostician import FailureDiagnostician
from agent.planner import QueryPlanner
from backend.services.retrieval_service import RetrievalService, get_retrieval_service
from generation.base import AtomicClaim, CandidateAnswer
from generation.vlm import GroundedVisionLanguageModel
from ingestion.schemas import CanonicalEvidence, ModalityType
from verification.abstention import SelectiveAbstentionEngine
from verification.base import ClaimVerificationResult, CrossModalConflict, VerificationStatus
from verification.conflict_detector import CrossModalConflictDetector
from verification.decomposer import AtomicClaimDecomposer
from verification.scoring import EvidenceScorer
from verification.verifier import CrossModalEvidenceVerifier

logger = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    """The working state dictionary tracked across LangGraph nodes."""
    query: str
    document_id: Optional[str]
    plan: Optional[QueryPlan]
    evidence: List[CanonicalEvidence]
    retrieval_scores: List[float]
    candidate_answer: Optional[CandidateAnswer]
    claims: List[AtomicClaim]
    claim_results: List[ClaimVerificationResult]
    conflicts: List[CrossModalConflict]
    iteration: int
    max_iterations: int
    vcs_score: float
    vcs_breakdown: Dict[str, Any]
    abstained: bool
    final_answer: str
    overall_status: VerificationStatus
    warnings: List[str]
    current_node: str


class MultimodalAgent:
    """End-to-end Agentic Multimodal RAG with verification and loop control."""

    def __init__(
        self,
        retrieval_service: Optional[RetrievalService] = None,
        max_iterations: int = 3,
    ):
        self.retrieval_service = retrieval_service or get_retrieval_service()
        self.max_iterations = max_iterations
        
        self.planner = QueryPlanner()
        self.vlm = GroundedVisionLanguageModel()
        self.decomposer = AtomicClaimDecomposer()
        self.verifier = CrossModalEvidenceVerifier()
        self.conflict_detector = CrossModalConflictDetector()
        self.diagnostician = FailureDiagnostician()
        self.scorer = EvidenceScorer()
        self.abstention_engine = SelectiveAbstentionEngine()

        self.workflow = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Construct the compiled LangGraph state graph."""
        graph = StateGraph(AgentState)

        # Add Nodes
        graph.add_node("plan_query", self._node_plan_query)
        graph.add_node("retrieve_evidence", self._node_retrieve_evidence)
        graph.add_node("generate_candidate", self._node_generate_candidate)
        graph.add_node("decompose_claims", self._node_decompose_claims)
        graph.add_node("verify_evidence", self._node_verify_evidence)
        graph.add_node("diagnose_and_re_retrieve", self._node_diagnose_and_re_retrieve)
        graph.add_node("finalize_or_abstain", self._node_finalize_or_abstain)

        # Set Entry Point
        graph.set_entry_point("plan_query")

        # Set Transitions
        graph.add_edge("plan_query", "retrieve_evidence")
        graph.add_edge("retrieve_evidence", "generate_candidate")
        graph.add_edge("generate_candidate", "decompose_claims")
        graph.add_edge("decompose_claims", "verify_evidence")

        # Conditional Edge after Verification
        graph.add_conditional_edges(
            "verify_evidence",
            self._route_after_verification,
            {
                "loop": "diagnose_and_re_retrieve",
                "finalize": "finalize_or_abstain",
            },
        )

        # Loop transition
        graph.add_edge("diagnose_and_re_retrieve", "generate_candidate")
        graph.add_edge("finalize_or_abstain", END)

        return graph.compile()

    # --- Node Implementations ---

    def _node_plan_query(self, state: AgentState) -> Dict[str, Any]:
        """Node 1: Analyze query and compile structured query plan (Milestone 3)."""
        query = state.get("query", "")
        plan = self.planner.create_plan(query)
        return {
            "plan": plan,
            "iteration": state.get("iteration", 1),
            "max_iterations": state.get("max_iterations", self.max_iterations),
            "current_node": "plan_query",
        }

    def _node_retrieve_evidence(self, state: AgentState) -> Dict[str, Any]:
        """Node 2: Retrieve multimodal evidence using plan constraints (Milestone 2 & 4)."""
        query = state.get("query", "")
        plan = state.get("plan")
        doc_id = state.get("document_id")

        mods = plan.required_modalities if plan else None
        target_pages = plan.target_pages if plan else None

        results = self.retrieval_service.retrieve(
            query=query,
            document_id=doc_id,
            modalities=mods,
            target_pages=target_pages,
            top_k=5,
        )

        evidence = [item for item, _ in results]
        scores = [score for _, score in results]

        return {
            "evidence": evidence,
            "retrieval_scores": scores,
            "current_node": "retrieve_evidence",
        }

    def _node_generate_candidate(self, state: AgentState) -> Dict[str, Any]:
        """Node 3: Generate grounded candidate answer (Milestone 4)."""
        query = state.get("query", "")
        evidence = state.get("evidence", [])
        candidate = self.vlm.generate_candidate_answer(query=query, evidence=evidence)

        return {
            "candidate_answer": candidate,
            "current_node": "generate_candidate",
        }

    def _node_decompose_claims(self, state: AgentState) -> Dict[str, Any]:
        """Node 4: Decompose candidate answer into atomic testable assertions (Milestone 5)."""
        candidate = state.get("candidate_answer")
        if candidate:
            claims = self.decomposer.decompose(candidate)
        else:
            claims = []

        return {
            "claims": claims,
            "current_node": "decompose_claims",
        }

    def _node_verify_evidence(self, state: AgentState) -> Dict[str, Any]:
        """Node 5: Verify atomic claims and detect cross-modal conflicts (Milestone 6)."""
        claims = state.get("claims", [])
        evidence = state.get("evidence", [])

        claim_results = self.verifier.verify_claims(claims=claims, evidence=evidence)
        conflicts = self.conflict_detector.detect_conflicts(evidence=evidence, claims=claims)

        return {
            "claim_results": claim_results,
            "conflicts": conflicts,
            "current_node": "verify_evidence",
        }

    def _route_after_verification(self, state: AgentState) -> str:
        """Route to re-retrieval loop if contradictions/insufficiencies found, or finalize."""
        claim_results = state.get("claim_results", [])
        conflicts = state.get("conflicts", [])
        iteration = state.get("iteration", 1)
        max_iter = state.get("max_iterations", self.max_iterations)

        has_failures = any(
            c.status in [VerificationStatus.CONTRADICTED, VerificationStatus.INSUFFICIENT, VerificationStatus.UNSUPPORTED]
            for c in claim_results
        ) or len(conflicts) > 0

        if has_failures and iteration < max_iter:
            return "loop"
        return "finalize"

    def _node_diagnose_and_re_retrieve(self, state: AgentState) -> Dict[str, Any]:
        """Node 6: Diagnose failure, expand query, and perform secondary retrieval (Milestone 7)."""
        failures = [
            c for c in state.get("claim_results", [])
            if c.status in [VerificationStatus.CONTRADICTED, VerificationStatus.INSUFFICIENT, VerificationStatus.UNSUPPORTED]
        ]
        conflicts = state.get("conflicts", [])
        query = state.get("query", "")
        current_iter = state.get("iteration", 1)
        doc_id = state.get("document_id")

        re_action = self.diagnostician.diagnose(
            failures=failures,
            conflicts=conflicts,
            current_query=query,
            iteration=current_iter + 1,
        )

        existing_evidence = state.get("evidence", [])
        existing_ids = {e.evidence_id for e in existing_evidence}

        if re_action:
            # Re-retrieve with expanded query
            new_results = self.retrieval_service.retrieve(
                query=re_action.expanded_query,
                document_id=doc_id,
                modalities=re_action.target_modalities,
                top_k=4,
            )
            # Merge novel evidence
            for ev, score in new_results:
                if ev.evidence_id not in existing_ids:
                    existing_evidence.append(ev)
                    existing_ids.add(ev.evidence_id)

        return {
            "evidence": existing_evidence,
            "iteration": current_iter + 1,
            "current_node": "diagnose_and_re_retrieve",
        }

    def _node_finalize_or_abstain(self, state: AgentState) -> Dict[str, Any]:
        """Node 7: Calculate VCS score and evaluate selective abstention (Milestone 8)."""
        claim_results = state.get("claim_results", [])
        evidence = state.get("evidence", [])
        conflicts = state.get("conflicts", [])
        retrieval_scores = state.get("retrieval_scores", [])
        candidate = state.get("candidate_answer")
        claims = state.get("claims", [])

        # 1. Compute VCS
        vcs_score, breakdown = self.scorer.calculate_vcs(
            claim_results=claim_results,
            evidence=evidence,
            conflicts=conflicts,
            retrieval_scores=retrieval_scores,
        )

        # 2. Evaluate Abstention
        evaluation = self.abstention_engine.evaluate(
            vcs_score=vcs_score,
            candidate_answer=candidate,
            claims=claims,
            claim_results=claim_results,
            conflicts=conflicts,
            evidence=evidence,
        )

        return {
            "vcs_score": vcs_score,
            "vcs_breakdown": breakdown,
            "abstained": evaluation["abstained"],
            "final_answer": evaluation["final_text"],
            "overall_status": evaluation["status"],
            "warnings": evaluation["warnings"],
            "current_node": "finalize_or_abstain",
        }

    def run(self, query: str, document_id: Optional[str] = None) -> AgentState:
        """Synchronously execute the full agentic verification state machine."""
        initial_state: AgentState = {
            "query": query,
            "document_id": document_id,
            "iteration": 1,
            "max_iterations": self.max_iterations,
        }
        final_state = self.workflow.invoke(initial_state)
        return final_state

    async def astream(self, input_dict: Dict[str, Any]):
        """Async generator streaming intermediate node updates."""
        initial_state: AgentState = {
            "query": input_dict.get("query", ""),
            "document_id": input_dict.get("document_id"),
            "iteration": 1,
            "max_iterations": input_dict.get("max_iterations", self.max_iterations),
        }
        async for output in self.workflow.astream(initial_state):
            yield output
