"""LangGraph Multi-Agent Orchestration & State Machine (Milestone 7).

Orchestrates the end-to-end adaptive verification workflow:
1. Plan Query (LLM/Heuristic QueryPlanner + Sub-Query Decomposition)
2. Hybrid Multimodal Retrieval (Multi-Subquery RRF + SigLIP Visual + BM25 + Cross-Encoder Rerank)
3. CRAG Chunk Relevance Grading (Filter irrelevant chunks / rewrite query if needed)
4. Grounded Multimodal Candidate Generation (Gemini VLM with Image + Text + Table)
5. Atomic Claim Decomposition
6. Cross-Modal Evidence Verification & Conflict Detection
7. Agentic Failure Diagnosis & Re-Retrieval Loops
8. Evidence Scoring (VCS) & Selective Abstention
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, TypedDict
from langgraph.graph import END, StateGraph
from agent.base import QueryPlan
from agent.diagnostician import FailureDiagnostician
from agent.grader import CRAGRelevanceGrader
from agent.planner import QueryPlanner
from backend.services.retrieval_service import RetrievalService, get_retrieval_service
from generation.base import AtomicClaim, CandidateAnswer
from generation.llm_client import MultimodalLLMClient
from generation.vlm import GroundedVisionLanguageModel
from ingestion.schemas import CanonicalEvidence
from retrieval.fusion import reciprocal_rank_fusion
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
    crag_rewrites: int
    crag_summary: str
    vcs_score: float
    vcs_breakdown: Dict[str, Any]
    abstained: bool
    final_answer: str
    overall_status: VerificationStatus
    workflow_outcome: str
    queries_attempted: List[str]
    retry_reason: Optional[str]
    warnings: List[str]
    current_node: str
    token_usage: Dict[str, int]
    # Ablation controls
    use_planner: bool
    use_bm25: bool
    use_visual: bool
    use_reranker: Optional[bool]
    use_crag: bool
    use_verification_loop: bool


def _merge_usage(acc: Optional[Dict[str, int]], delta: Optional[Dict[str, int]]) -> Dict[str, int]:
    base = dict(acc or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    if not delta:
        return base
    base["prompt_tokens"] = base.get("prompt_tokens", 0) + int(delta.get("prompt_tokens", 0))
    base["completion_tokens"] = base.get("completion_tokens", 0) + int(delta.get("completion_tokens", 0))
    base["total_tokens"] = base.get("total_tokens", 0) + int(delta.get("total_tokens", 0))
    return base


class MultimodalAgent:
    """End-to-end Agentic Multimodal RAG with CRAG, verification, and loop control."""

    def __init__(
        self,
        retrieval_service: Optional[RetrievalService] = None,
        max_iterations: int = 3,
        llm_client: Optional[MultimodalLLMClient] = None,
    ):
        self.retrieval_service = retrieval_service or get_retrieval_service()
        self.max_iterations = max_iterations
        self.llm_client = llm_client or MultimodalLLMClient()

        self.planner = QueryPlanner(llm_client=self.llm_client)
        self.grader = CRAGRelevanceGrader(llm_client=self.llm_client)
        self.vlm = GroundedVisionLanguageModel(llm_client=self.llm_client)
        self.decomposer = AtomicClaimDecomposer(llm_client=self.llm_client)
        self.verifier = CrossModalEvidenceVerifier(llm_client=self.llm_client)
        self.conflict_detector = CrossModalConflictDetector(llm_client=self.llm_client)
        self.diagnostician = FailureDiagnostician(llm_client=self.llm_client)
        self.scorer = EvidenceScorer()
        self.abstention_engine = SelectiveAbstentionEngine()

        self.workflow = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Construct the compiled LangGraph state graph."""
        graph = StateGraph(AgentState)

        graph.add_node("plan_query", self._node_plan_query)
        graph.add_node("retrieve_evidence", self._node_retrieve_evidence)
        graph.add_node("grade_evidence", self._node_grade_evidence)
        graph.add_node("generate_candidate", self._node_generate_candidate)
        graph.add_node("decompose_claims", self._node_decompose_claims)
        graph.add_node("verify_evidence", self._node_verify_evidence)
        graph.add_node("diagnose_and_re_retrieve", self._node_diagnose_and_re_retrieve)
        graph.add_node("finalize_or_abstain", self._node_finalize_or_abstain)

        graph.set_entry_point("plan_query")
        graph.add_edge("plan_query", "retrieve_evidence")
        graph.add_edge("retrieve_evidence", "grade_evidence")

        graph.add_conditional_edges(
            "grade_evidence",
            self._route_after_crag,
            {
                "rewrite_retrieve": "retrieve_evidence",
                "generate": "generate_candidate",
            },
        )

        graph.add_edge("generate_candidate", "decompose_claims")
        graph.add_edge("decompose_claims", "verify_evidence")

        graph.add_conditional_edges(
            "verify_evidence",
            self._route_after_verification,
            {
                "loop": "diagnose_and_re_retrieve",
                "finalize": "finalize_or_abstain",
            },
        )

        graph.add_edge("diagnose_and_re_retrieve", "generate_candidate")
        graph.add_edge("finalize_or_abstain", END)

        return graph.compile()

    # --- Node Implementations ---

    def _node_plan_query(self, state: AgentState) -> Dict[str, Any]:
        query = state.get("query", "")
        use_planner = state.get("use_planner", True)
        usage = state.get("token_usage")

        if use_planner:
            plan = self.planner.create_plan(query)
            usage = _merge_usage(usage, self.planner.last_token_usage.to_dict())
            logger.info(
                f"[Agentic Plan] Intent: '{plan.reasoning_intent}', Sub-queries: {len(plan.sub_queries)}, "
                f"Modalities: {[m.value for m in plan.required_modalities]}, Target pages: {plan.target_pages}"
            )
        else:
            plan = QueryPlan(raw_query=query, required_modalities=[], sub_queries=[query])

        return {
            "plan": plan,
            "iteration": state.get("iteration", 1),
            "max_iterations": state.get("max_iterations", self.max_iterations),
            "crag_rewrites": 0,
            "queries_attempted": [query],
            "token_usage": usage,
            "current_node": "plan_query",
        }

    def _node_retrieve_evidence(self, state: AgentState) -> Dict[str, Any]:
        """Retrieve multimodal evidence by executing decomposed sub-queries and fusing via RRF."""
        query = state.get("query", "")
        plan = state.get("plan")
        doc_id = state.get("document_id")
        use_bm25 = state.get("use_bm25", True)
        use_visual = state.get("use_visual", True)
        use_reranker = state.get("use_reranker", None)
        use_planner = state.get("use_planner", True)

        sub_queries = (plan.sub_queries if (plan and plan.sub_queries) else [query])[:4]
        target_pages = plan.target_pages if (plan and use_planner) else None
        default_mods = [m.value for m in plan.required_modalities] if (plan and use_planner and plan.required_modalities) else None

        # Always also include the raw query in multi-subquery execution for safety
        if query not in sub_queries and len(sub_queries) > 1:
            sub_queries = [query] + sub_queries[:3]

        per_sq_lists: List[List[Tuple[CanonicalEvidence, float]]] = []
        sq_mod_map = plan.sub_query_modalities if plan else {}

        # Always include an unfiltered hybrid pass alongside targeted sub-queries so
        # modality/page hints boost precision without hiding supporting cross-page context.
        global_res = self.retrieval_service.retrieve(
            query=query,
            document_id=doc_id,
            modalities=None,
            target_pages=None,
            top_k=5,
            use_bm25=use_bm25,
            use_visual=use_visual,
            use_reranker=use_reranker,
        )
        if global_res:
            per_sq_lists.append(global_res)

        for sq in sub_queries:
            sq_mods = None
            if use_planner:
                if sq in sq_mod_map and sq_mod_map[sq]:
                    sq_mods = [m.value for m in sq_mod_map[sq]]
                elif len(sub_queries) == 1:
                    sq_mods = default_mods

            res = self.retrieval_service.retrieve(
                query=sq,
                document_id=doc_id,
                modalities=sq_mods,
                target_pages=target_pages,
                top_k=5,
                use_bm25=use_bm25,
                use_visual=use_visual,
                use_reranker=use_reranker,
            )
            if not res and (sq_mods is not None or target_pages is not None):
                res = self.retrieval_service.retrieve(
                    query=sq,
                    document_id=doc_id,
                    modalities=None,
                    target_pages=None,
                    top_k=5,
                    use_bm25=use_bm25,
                    use_visual=use_visual,
                    use_reranker=use_reranker,
                )
            if res:
                per_sq_lists.append(res)

        if len(per_sq_lists) == 1:
            merged_results = per_sq_lists[0][:6]
        elif len(per_sq_lists) > 1:
            # Fuse across sub-queries preserving best single-query score
            fused = reciprocal_rank_fusion(per_sq_lists, k=60, top_k=6)
            best_score_map: Dict[str, float] = {}
            for rlist in per_sq_lists:
                for ev, sc in rlist:
                    best_score_map[ev.evidence_id] = max(best_score_map.get(ev.evidence_id, 0.0), float(sc))
            merged_results = [(ev, best_score_map.get(ev.evidence_id, sc)) for ev, sc in fused]
        else:
            merged_results = []

        evidence = [item for item, _ in merged_results]
        scores = [float(score) for _, score in merged_results]

        ev_summary = [f"[{e.evidence_id} (p.{e.page}, {e.modality.value}, score={s:.3f})]" for e, s in zip(evidence, scores)]
        logger.info(f"[Node: Retrieve] Sub-queries={len(sub_queries)} -> Retrieved {len(evidence)} chunks: {' '.join(ev_summary)}")

        return {
            "evidence": evidence,
            "retrieval_scores": scores,
            "current_node": "retrieve_evidence",
        }

    def _node_grade_evidence(self, state: AgentState) -> Dict[str, Any]:
        """CRAG node: grade chunk relevance and rewrite query once if all chunks are off-topic."""
        if not state.get("use_crag", True):
            return {
                "crag_summary": "CRAG disabled (ablation).",
                "current_node": "grade_evidence",
            }

        query = state.get("query", "")
        evidence = state.get("evidence", [])
        scores = state.get("retrieval_scores", [])
        rewrites = state.get("crag_rewrites", 0)
        queries_attempted = list(state.get("queries_attempted", [query]))
        usage = state.get("token_usage")

        grade_res = self.grader.grade(query=query, evidence=evidence, scores=scores)
        usage = _merge_usage(usage, grade_res.token_usage.to_dict())

        update: Dict[str, Any] = {
            "evidence": grade_res.relevant_evidence,
            "retrieval_scores": grade_res.relevant_scores,
            "crag_summary": grade_res.grade_summary,
            "token_usage": usage,
            "current_node": "grade_evidence",
        }

        if (
            grade_res.needs_rewrite
            and rewrites < 1
            and grade_res.rewritten_query
            and grade_res.rewritten_query not in queries_attempted
        ):
            queries_attempted.append(grade_res.rewritten_query)
            plan = state.get("plan")
            if plan:
                plan = plan.model_copy(deep=True)
                plan.sub_queries = [grade_res.rewritten_query]
                plan.target_pages = None
            update["plan"] = plan
            update["crag_rewrites"] = rewrites + 1
            update["queries_attempted"] = queries_attempted
            update["retry_reason"] = "crag_rewrite"
            logger.info(f"[Node: CRAG] Triggering query rewrite: '{grade_res.rewritten_query}'")
        else:
            update["retry_reason"] = None

        return update

    def _route_after_crag(self, state: AgentState) -> str:
        if state.get("retry_reason") == "crag_rewrite":
            return "rewrite_retrieve"
        return "generate"

    def _node_generate_candidate(self, state: AgentState) -> Dict[str, Any]:
        """Node 3: Generate grounded multimodal candidate answer."""
        query = state.get("query", "")
        evidence = state.get("evidence", [])
        iter_num = state.get("iteration", 1)
        use_visual = state.get("use_visual", True)

        candidate = self.vlm.generate_candidate_answer(
            query=query,
            evidence=evidence,
            include_images=use_visual,
            decompose_claims=False,
        )
        usage = _merge_usage(state.get("token_usage"), candidate.token_usage)
        logger.info(f"[Node: Candidate Gen] Iteration {iter_num}: Generated answer citing {candidate.evidence_used}")

        return {
            "candidate_answer": candidate,
            "token_usage": usage,
            "current_node": "generate_candidate",
        }

    def _node_decompose_claims(self, state: AgentState) -> Dict[str, Any]:
        """Node 4: Decompose candidate answer into atomic testable assertions."""
        candidate = state.get("candidate_answer")
        if not state.get("use_verification_loop", True):
            return {
                "claims": [],
                "current_node": "decompose_claims",
            }
        claims = self.decomposer.decompose(candidate) if candidate else []
        usage = _merge_usage(state.get("token_usage"), self.decomposer.last_token_usage.to_dict())
        logger.info(f"[Node: Decompose] Extracted {len(claims)} atomic claims from candidate answer.")

        return {
            "claims": claims,
            "token_usage": usage,
            "current_node": "decompose_claims",
        }

    def _node_verify_evidence(self, state: AgentState) -> Dict[str, Any]:
        """Node 5: Verify atomic claims, detect cross-modal conflicts, and classify outcome."""
        if not state.get("use_verification_loop", True):
            return {
                "claim_results": [],
                "conflicts": [],
                "workflow_outcome": "ANSWERABLE" if state.get("evidence") else "UNANSWERABLE",
                "current_node": "verify_evidence",
            }

        claims = state.get("claims", [])
        evidence = state.get("evidence", [])
        iteration = state.get("iteration", 1)
        max_iter = state.get("max_iterations", self.max_iterations)

        claim_results = self.verifier.verify_claims(
            claims=claims,
            evidence=evidence,
            retrieval_scores=state.get("retrieval_scores"),
        )
        conflicts = self.conflict_detector.detect_conflicts(evidence=evidence, claims=claims)

        usage = _merge_usage(state.get("token_usage"), self.verifier.last_token_usage.to_dict())
        usage = _merge_usage(usage, self.conflict_detector.last_token_usage.to_dict())

        n_supp = sum(1 for c in claim_results if c.status == VerificationStatus.SUPPORTED)
        n_contra = sum(1 for c in claim_results if c.status == VerificationStatus.CONTRADICTED)
        n_fail = sum(1 for c in claim_results if c.status in [VerificationStatus.INSUFFICIENT, VerificationStatus.UNSUPPORTED])

        if len(conflicts) > 0 or n_contra > 0:
            outcome = "CONTRADICTORY_EVIDENCE"
        elif n_supp > 0 and n_fail == 0:
            outcome = "ANSWERABLE"
        elif not evidence:
            outcome = "UNANSWERABLE"
        elif (
            n_supp == 0
            and state.get("crag_rewrites", 0) >= 1
            and state.get("candidate_answer") is not None
            and any(
                p in (state["candidate_answer"].answer_text or "").lower()[:220]
                for p in ("does not contain", "does not mention", "does not provide", "insufficient evidence", "cannot determine", "no information")
            )
        ):
            outcome = "UNANSWERABLE"
        elif n_supp > 0 and n_fail > 0:
            outcome = "NEEDS_RETRIEVAL" if iteration < max_iter else "ANSWERABLE"
        else:
            outcome = "NEEDS_RETRIEVAL" if iteration < max_iter else "UNANSWERABLE"

        logger.info(
            f"[Node: Verification] Claims: {len(claims)} (Supp={n_supp}, Contra={n_contra}, "
            f"Insuff/Unsupp={n_fail}), Conflicts={len(conflicts)}, Outcome={outcome}"
        )

        return {
            "claim_results": claim_results,
            "conflicts": conflicts,
            "workflow_outcome": outcome,
            "token_usage": usage,
            "current_node": "verify_evidence",
        }

    def _route_after_verification(self, state: AgentState) -> str:
        """Route to re-retrieval loop if contradictions/insufficiencies found and budget remains."""
        if not state.get("use_verification_loop", True):
            return "finalize"

        outcome = state.get("workflow_outcome", "UNANSWERABLE")
        iteration = state.get("iteration", 1)
        max_iter = state.get("max_iterations", self.max_iterations)

        if outcome == "ANSWERABLE":
            return "finalize"
        if outcome in ("NEEDS_RETRIEVAL", "CONTRADICTORY_EVIDENCE") and iteration < max_iter:
            logger.info(f"[Loop Decision] Outcome={outcome}, Iter {iteration}/{max_iter} -> Triggering re-retrieval.")
            return "loop"
        return "finalize"

    def _node_diagnose_and_re_retrieve(self, state: AgentState) -> Dict[str, Any]:
        """Node 6: Diagnose failure, expand query, and perform targeted secondary retrieval."""
        failures = [
            c for c in state.get("claim_results", [])
            if c.status in [VerificationStatus.CONTRADICTED, VerificationStatus.INSUFFICIENT, VerificationStatus.UNSUPPORTED]
        ]
        conflicts = state.get("conflicts", [])
        query = state.get("query", "")
        current_iter = state.get("iteration", 1)
        doc_id = state.get("document_id")
        queries_attempted = list(state.get("queries_attempted", [query]))
        existing_evidence = list(state.get("evidence", []))
        use_bm25 = state.get("use_bm25", True)
        use_visual = state.get("use_visual", True)
        use_reranker = state.get("use_reranker", None)

        re_action = self.diagnostician.diagnose(
            failures=failures,
            conflicts=conflicts,
            current_query=query,
            iteration=current_iter + 1,
            queries_attempted=queries_attempted,
            existing_evidence=existing_evidence,
        )
        usage = _merge_usage(state.get("token_usage"), self.diagnostician.last_token_usage.to_dict())

        existing_ids = {e.evidence_id for e in existing_evidence}
        current_scores = state.get("retrieval_scores", [])
        score_map = {e.evidence_id: s for e, s in zip(existing_evidence, current_scores)}

        novel_count = 0
        if re_action and re_action.expanded_query not in queries_attempted:
            expanded_q = re_action.expanded_query
            queries_attempted.append(expanded_q)
            logger.info(f"[Node: Diagnose & Re-retrieve] Iter {current_iter + 1}: Query='{expanded_q}'")

            new_results = self.retrieval_service.retrieve(
                query=expanded_q,
                document_id=doc_id,
                modalities=[m.value for m in re_action.target_modalities] if re_action.target_modalities else None,
                target_pages=re_action.target_pages,
                top_k=5,
                use_bm25=use_bm25,
                use_visual=use_visual,
                use_reranker=use_reranker,
            )
            if not new_results and re_action.target_pages:
                new_results = self.retrieval_service.retrieve(
                    query=expanded_q,
                    document_id=doc_id,
                    modalities=None,
                    target_pages=None,
                    top_k=5,
                    use_bm25=use_bm25,
                    use_visual=use_visual,
                    use_reranker=use_reranker,
                )

            for ev, score in new_results:
                if ev.evidence_id not in existing_ids:
                    existing_evidence.append(ev)
                    existing_ids.add(ev.evidence_id)
                    score_map[ev.evidence_id] = float(score)
                    novel_count += 1
                else:
                    score_map[ev.evidence_id] = max(score_map.get(ev.evidence_id, 0.0), float(score))

            logger.info(f"[Node: Diagnose & Re-retrieve] Added {novel_count} novel chunks (pool={len(existing_evidence)})")

        q_tokens = set(query.lower().split())
        def _ev_priority(ev: CanonicalEvidence) -> float:
            ev_text = f"{ev.section or ''} {ev.caption or ''} {ev.content}".lower()
            overlap = sum(1 for t in q_tokens if t in ev_text) / max(len(q_tokens), 1)
            sim = score_map.get(ev.evidence_id, 0.0)
            return 0.35 * overlap + 0.65 * sim

        existing_evidence.sort(key=_ev_priority, reverse=True)
        existing_evidence = existing_evidence[:8]
        updated_scores = [score_map.get(e.evidence_id, 0.5) for e in existing_evidence]

        return {
            "evidence": existing_evidence,
            "retrieval_scores": updated_scores,
            "iteration": current_iter + 1,
            "queries_attempted": queries_attempted,
            "token_usage": usage,
            "current_node": "diagnose_and_re_retrieve",
        }

    def _node_finalize_or_abstain(self, state: AgentState) -> Dict[str, Any]:
        """Node 7: Calculate VCS score and evaluate selective abstention."""
        candidate = state.get("candidate_answer")
        evidence = state.get("evidence", [])
        iteration = state.get("iteration", 1)

        if not state.get("use_verification_loop", True):
            return {
                "vcs_score": 0.75 if evidence else 0.0,
                "vcs_breakdown": {"mode": "verification_disabled"},
                "abstained": False if evidence else True,
                "final_answer": candidate.answer_text if candidate else "Insufficient evidence found.",
                "overall_status": VerificationStatus.SUPPORTED if evidence else VerificationStatus.INSUFFICIENT,
                "warnings": [],
                "current_node": "finalize_or_abstain",
            }

        claim_results = state.get("claim_results", [])
        conflicts = state.get("conflicts", [])
        retrieval_scores = state.get("retrieval_scores", [])
        claims = state.get("claims", [])

        vcs_score, breakdown = self.scorer.calculate_vcs(
            claim_results=claim_results,
            evidence=evidence,
            conflicts=conflicts,
            retrieval_scores=retrieval_scores,
        )

        evaluation = self.abstention_engine.evaluate(
            vcs_score=vcs_score,
            candidate_answer=candidate,
            claims=claims,
            claim_results=claim_results,
            conflicts=conflicts,
            evidence=evidence,
        )

        # If Case 0 abstained because the candidate explicitly stated the document lacks
        # the requested information, ensure VCS does not reflect high confidence from a
        # verified negative/refusal meta-claim.
        if evaluation["abstained"] and evaluation["status"] == VerificationStatus.INSUFFICIENT and vcs_score >= self.abstention_engine.low_threshold:
            pos_sum = max(self.scorer.w1 + self.scorer.w2 + self.scorer.w4, 1e-6)
            nw1 = self.scorer.w1 / pos_sum
            nw4 = self.scorer.w4 / pos_sum
            vcs_score = round(
                max(0.0, min(self.abstention_engine.low_threshold - 0.05, nw1 * breakdown["avg_retrieval_score"] + nw4 * breakdown["consistency_score"] - breakdown["contradiction_penalty"])),
                4,
            )
            breakdown["vcs_score"] = vcs_score
            breakdown["abstention_override"] = "candidate_declined_insufficient_evidence"

        logger.info(
            f"[Node: Finalize] Iterations={iteration}, VCS={vcs_score:.4f}, "
            f"Abstained={evaluation['abstained']}, Status={evaluation['status'].value if hasattr(evaluation['status'], 'value') else evaluation['status']}"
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

    def run(
        self,
        query: str,
        document_id: Optional[str] = None,
        use_planner: bool = True,
        use_bm25: bool = True,
        use_visual: bool = True,
        use_reranker: Optional[bool] = None,
        use_crag: bool = True,
        use_verification_loop: bool = True,
        max_iterations: Optional[int] = None,
    ) -> AgentState:
        """Synchronously execute the full agentic verification state machine."""
        initial_state: AgentState = {
            "query": query,
            "document_id": document_id,
            "iteration": 1,
            "max_iterations": max_iterations if max_iterations is not None else self.max_iterations,
            "use_planner": use_planner,
            "use_bm25": use_bm25,
            "use_visual": use_visual,
            "use_reranker": use_reranker,
            "use_crag": use_crag,
            "use_verification_loop": use_verification_loop,
            "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
        return self.workflow.invoke(initial_state)

    async def astream(self, input_dict: Dict[str, Any]):
        """Async generator streaming intermediate node updates."""
        initial_state: AgentState = {
            "query": input_dict.get("query", ""),
            "document_id": input_dict.get("document_id"),
            "iteration": 1,
            "max_iterations": input_dict.get("max_iterations", self.max_iterations),
            "use_planner": input_dict.get("use_planner", True),
            "use_bm25": input_dict.get("use_bm25", True),
            "use_visual": input_dict.get("use_visual", True),
            "use_reranker": input_dict.get("use_reranker", None),
            "use_crag": input_dict.get("use_crag", True),
            "use_verification_loop": input_dict.get("use_verification_loop", True),
            "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
        async for output in self.workflow.astream(initial_state):
            yield output
