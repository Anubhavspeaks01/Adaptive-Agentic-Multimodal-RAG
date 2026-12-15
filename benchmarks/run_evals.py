"""Benchmark Runner and Baseline/Ablation Evaluation Suite (Milestone 8).

Runs real end-to-end execution (with isolated vector store per scenario) across:
- B1: VLM-Only (No Retrieval)
- B2: Text-Only Naive RAG
- B3: Standard MM-RAG (Single-Pass Hybrid + Visual + Reranker)
- B4: Proposed Adaptive Agentic MM-RAG (Full Pipeline)
Plus 4 Paper Ablations:
- Ours w/o Cross-Encoder Reranker
- Ours w/o Hybrid BM25 (Dense-only)
- Ours w/o Visual/VLM Grounding
- Ours w/o CRAG Grader & Self-Verification Loop
"""

import csv
import json
import logging
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from typing import Any, Dict, List, Optional
from tabulate import tabulate
from agent.graph import MultimodalAgent
from backend.services.retrieval_service import RetrievalService
from benchmarks.benchmark_dataset import get_conflict_benchmark_dataset
from benchmarks.metrics_calc import (
    calculate_grounding_metrics,
    compute_rouge_l,
    compute_semantic_similarity_batch,
    judge_faithfulness_and_relevance,
)
from generation.llm_client import MultimodalLLMClient
from generation.vlm import GroundedVisionLanguageModel
from ingestion.schemas import ModalityType
from retrieval.embeddings.text_embeddings import FastTextEmbeddingModel
from retrieval.hybrid_retriever import HybridMultimodalRetriever
from retrieval.indexer import MultimodalIndexer
from retrieval.reranker import CrossEncoderReranker
from retrieval.vector_stores.faiss_store import FaissVectorStore
from verification.decomposer import AtomicClaimDecomposer
from verification.verifier import CrossModalEvidenceVerifier

logger = logging.getLogger(__name__)


class _InMemoryRetrievalAdapter:
    """Lightweight isolated RetrievalService adapter for conflict scenario evaluation."""

    def __init__(self, retriever: HybridMultimodalRetriever):
        self.retriever = retriever

    def retrieve(
        self,
        query: str,
        document_id: Optional[str] = None,
        modalities: Optional[List[str]] = None,
        target_pages: Optional[List[int]] = None,
        top_k: int = 5,
        use_bm25: bool = True,
        use_visual: bool = True,
        use_reranker: Optional[bool] = None,
    ):
        parsed_mods = None
        if modalities:
            parsed_mods = [
                m if isinstance(m, ModalityType) else ModalityType(m)
                for m in modalities
                if (isinstance(m, ModalityType) or m in [e.value for e in ModalityType])
            ]
        return self.retriever.retrieve(
            query=query,
            top_k=top_k,
            modalities=parsed_mods,
            document_id=document_id,
            target_pages=target_pages,
            use_bm25=use_bm25,
            use_visual=use_visual,
            use_reranker=use_reranker,
        )


class BenchmarkEvaluator:
    """Evaluates 4 baselines and 4 ablations on the cross-modal conflict benchmark dataset."""

    def __init__(self, use_fast_embeddings: Optional[bool] = None, offline: bool = False):
        self.dataset = get_conflict_benchmark_dataset()
        self.llm_client = MultimodalLLMClient(api_key="" if offline else None)
        self.vlm = GroundedVisionLanguageModel(llm_client=self.llm_client)
        self.decomposer = AtomicClaimDecomposer(llm_client=self.llm_client)
        self.verifier = CrossModalEvidenceVerifier(llm_client=self.llm_client)
        self._reranker_on = CrossEncoderReranker(enabled=True)
        self._reranker_off = CrossEncoderReranker(enabled=False)

        # Use configured real embeddings when active, or fast embeddings when offline/testing
        if use_fast_embeddings is True or offline:
            self.embedder = FastTextEmbeddingModel(dimension=1024)
        else:
            try:
                svc = RetrievalService()
                self.embedder = svc.text_embedder
            except Exception:
                self.embedder = FastTextEmbeddingModel(dimension=1024)

    def _build_scenario_retriever(self, tc, use_reranker: bool = True) -> _InMemoryRetrievalAdapter:
        dim = self.embedder.dimension
        store = FaissVectorStore(dimension=dim)
        indexer = MultimodalIndexer(vector_store=store, text_embedding_model=self.embedder)
        indexer.index_evidence_items(tc.evidence_pool)
        reranker = self._reranker_on if use_reranker else self._reranker_off
        retriever = HybridMultimodalRetriever(
            vector_store=store,
            text_embedding_model=self.embedder,
            reranker=reranker,
        )
        return _InMemoryRetrievalAdapter(retriever)

    def evaluate_all_baselines(self, include_ablations: bool = False, export_dir: Optional[str] = None) -> Dict[str, Any]:
        """Execute real end-to-end evaluation across baselines (and optional ablations)."""
        results: Dict[str, Any] = {}
        for label, key in [
            ("B1: VLM-Only", "vlm_only"),
            ("B2: Text-Only RAG", "text_rag"),
            ("B3: Standard MM-RAG", "standard_mm_rag"),
            ("B4: Proposed Agentic RAG", "proposed"),
        ]:
            print(f"\n▶ Evaluating {label} ({len(self.dataset)} conflict scenarios)...", flush=True)
            m = self._run_mode(key)
            results[label] = m
            if export_dir:
                export_results_artifacts(results, export_dir, "benchmark_conflict")
            print(
                f"  ✓ [{label}] Support={m['claim_support_rate']*100:.1f}% | Contra={m['contradiction_rate']*100:.1f}% | "
                f"AbstF1={m['abstention_f1']:.2f} | Faith={m['faithfulness']*100:.1f}% | Lat={m['latency_sec']:.2f}s",
                flush=True,
            )
        if include_ablations:
            results.update(self.evaluate_ablations(export_dir=export_dir, prior_results=results))
        return results

    def evaluate_ablations(
        self,
        export_dir: Optional[str] = None,
        prior_results: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute the 4 paper ablation studies on the conflict benchmark."""
        results: Dict[str, Any] = {}
        merged = dict(prior_results or {})
        for label, key in [
            ("Ablation: w/o Reranker", "ablation_no_reranker"),
            ("Ablation: w/o BM25", "ablation_no_bm25"),
            ("Ablation: w/o Visual", "ablation_no_visual"),
            ("Ablation: w/o CRAG & Verify", "ablation_no_crag_verify"),
        ]:
            print(f"\n▶ Evaluating {label} ({len(self.dataset)} conflict scenarios)...", flush=True)
            m = self._run_mode(key)
            results[label] = m
            merged[label] = m
            if export_dir:
                export_results_artifacts(merged, export_dir, "benchmark_conflict")
            print(
                f"  ✓ [{label}] Support={m['claim_support_rate']*100:.1f}% | Contra={m['contradiction_rate']*100:.1f}% | "
                f"AbstF1={m['abstention_f1']:.2f} | Faith={m['faithfulness']*100:.1f}% | Lat={m['latency_sec']:.2f}s",
                flush=True,
            )
        return results

    def _run_mode(self, mode: str) -> Dict[str, Any]:
        eval_records = []
        preds = []
        refs = []
        faith_scores = []
        rel_scores = []
        loops_list = []
        total_tokens = 0
        start_time = time.time()

        for tc in self.dataset:
            adapter = self._build_scenario_retriever(tc, use_reranker=(mode != "ablation_no_reranker"))

            if mode == "vlm_only":
                if self.llm_client.is_available:
                    resp = self.llm_client.generate(
                        prompt=f"Answer concisely without document context:\n{tc.query}",
                    )
                    ans_text = resp.text if resp else f"No retrieval performed for: {tc.query}"
                    if resp:
                        total_tokens += resp.usage.total_tokens
                else:
                    ans_text = f"Direct ungrounded guess for: {tc.query}"

                cand = self.vlm.generate_candidate_answer(tc.query, [], decompose_claims=False)
                cand.answer_text = ans_text
                claims = self.decomposer.decompose(cand)
                claim_results = self.verifier.verify_claims(claims, tc.evidence_pool)
                abstained = False
                iters = 1
                used_ev = []

            elif mode == "text_rag":
                res = adapter.retrieve(
                    tc.query, modalities=["text"], top_k=5,
                    use_bm25=False, use_visual=False, use_reranker=False,
                )
                used_ev = [it for it, _ in res]
                cand = self.vlm.generate_candidate_answer(
                    tc.query, used_ev, include_images=False, decompose_claims=False
                )
                ans_text = cand.answer_text
                total_tokens += cand.token_usage.get("total_tokens", 0)
                claims = self.decomposer.decompose(cand)
                claim_results = self.verifier.verify_claims(claims, tc.evidence_pool)
                abstained = False if used_ev else True
                iters = 1

            elif mode == "standard_mm_rag":
                res = adapter.retrieve(
                    tc.query, top_k=5,
                    use_bm25=True, use_visual=True, use_reranker=True,
                )
                used_ev = [it for it, _ in res]
                cand = self.vlm.generate_candidate_answer(
                    tc.query, used_ev, include_images=True, decompose_claims=False
                )
                ans_text = cand.answer_text
                total_tokens += cand.token_usage.get("total_tokens", 0)
                claims = self.decomposer.decompose(cand)
                claim_results = self.verifier.verify_claims(claims, tc.evidence_pool)
                abstained = False
                iters = 1

            else:
                agent = MultimodalAgent(
                    retrieval_service=adapter,  # type: ignore[arg-type]
                    max_iterations=3,
                    llm_client=self.llm_client,
                )
                state = agent.run(
                    query=tc.query,
                    use_planner=True,
                    use_bm25=(mode != "ablation_no_bm25"),
                    use_visual=(mode != "ablation_no_visual"),
                    use_reranker=(mode != "ablation_no_reranker"),
                    use_crag=(mode != "ablation_no_crag_verify"),
                    use_verification_loop=(mode != "ablation_no_crag_verify"),
                )
                ans_text = state.get("final_answer", "")
                used_ev = state.get("evidence", [])
                claim_results = state.get("claim_results", [])
                # If verification loop was disabled in ablation, still audit claims post-hoc for measurement
                if mode == "ablation_no_crag_verify" and state.get("candidate_answer"):
                    claims = self.decomposer.decompose(state["candidate_answer"])
                    claim_results = self.verifier.verify_claims(claims, tc.evidence_pool)
                abstained = state.get("abstained", False)
                iters = state.get("iteration", 1)
                total_tokens += state.get("token_usage", {}).get("total_tokens", 0)

            eval_records.append({
                "scenario_id": tc.scenario_id,
                "claims": claim_results,
                "abstained": abstained,
                "expected_abstained": tc.expected_abstained,
            })
            preds.append(ans_text)
            refs.append(tc.gold_answer)
            loops_list.append(iters)

            judge = judge_faithfulness_and_relevance(
                query=tc.query,
                answer=ans_text,
                contexts=[e.content for e in used_ev],
                llm_client=self.llm_client,
            )
            faith_scores.append(judge["faithfulness"])
            rel_scores.append(judge["answer_relevance"])

        metrics = calculate_grounding_metrics(eval_records)
        rouge_scores = [compute_rouge_l(p, r) for p, r in zip(preds, refs)]
        bert_scores = compute_semantic_similarity_batch(preds, refs, embedder=self.embedder)

        metrics["rouge_l"] = round(sum(rouge_scores) / max(len(rouge_scores), 1), 4)
        metrics["bert_score"] = round(sum(bert_scores) / max(len(bert_scores), 1), 4)
        metrics["faithfulness"] = round(sum(faith_scores) / max(len(faith_scores), 1), 4)
        metrics["answer_relevance"] = round(sum(rel_scores) / max(len(rel_scores), 1), 4)
        metrics["avg_loops"] = round(sum(loops_list) / max(len(loops_list), 1), 2)
        metrics["avg_tokens"] = round(total_tokens / max(len(self.dataset), 1), 1)
        metrics["latency_sec"] = round((time.time() - start_time) / max(len(self.dataset), 1), 3)
        return metrics

    def print_benchmark_table(self, include_ablations: bool = False) -> str:
        """Run benchmark evaluation and return formatted Markdown table."""
        all_results = self.evaluate_all_baselines(include_ablations=include_ablations)
        return format_results_markdown(all_results)


def format_results_markdown(all_results: Dict[str, Dict[str, Any]]) -> str:
    table_rows = []
    for name, m in all_results.items():
        table_rows.append([
            name,
            f"{m.get('recall@5', 0.0) * 100:.1f}%" if "recall@5" in m else "-",
            f"{m.get('mrr', 0.0):.3f}" if "mrr" in m else "-",
            f"{m.get('faithfulness', 0.0) * 100:.1f}%",
            f"{m.get('answer_relevance', 0.0) * 100:.1f}%",
            f"{m.get('rouge_l', 0.0):.3f}",
            f"{m.get('bert_score', 0.0):.3f}",
            f"{m.get('claim_support_rate', 0.0) * 100:.1f}%",
            f"{m.get('contradiction_rate', 0.0) * 100:.1f}%",
            f"{m.get('abstention_f1', 0.0):.2f}",
            f"{m.get('avg_loops', 1.0):.2f}",
            f"{m.get('latency_sec', 0.0):.2f}s",
            f"{int(m.get('avg_tokens', 0))}",
        ])

    headers = [
        "Method", "R@5", "MRR", "Faith.", "Rel.", "ROUGE-L", "BERTScore",
        "Support↑", "Contra↓", "Abst.F1↑", "Loops", "Latency", "Tokens",
    ]
    return tabulate(table_rows, headers=headers, tablefmt="github")


def export_results_artifacts(
    all_results: Dict[str, Dict[str, Any]],
    output_dir: str,
    prefix: str,
) -> Dict[str, str]:
    """Export benchmark results to JSON, CSV, Markdown, and LaTeX booktabs tables."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / f"{prefix}.json"
    csv_path = out / f"{prefix}.csv"
    md_path = out / f"{prefix}.md"
    tex_path = out / f"{prefix}.tex"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    all_keys = sorted({k for m in all_results.values() for k in m.keys() if not isinstance(m[k], (dict, list))})
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method"] + all_keys)
        for name, m in all_results.items():
            writer.writerow([name] + [m.get(k, "") for k in all_keys])

    md_table = format_results_markdown(all_results)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_table + "\n")

    # LaTeX booktabs table
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"Method & R@5 $\uparrow$ & MRR $\uparrow$ & Faith. $\uparrow$ & Rel. $\uparrow$ & ROUGE-L $\uparrow$ & BERTScore $\uparrow$ & Support $\uparrow$ & Contra $\downarrow$ & Abst. F1 $\uparrow$ & Lat. (s) \\",
        r"\midrule",
    ]
    for name, m in all_results.items():
        safe_name = name.replace("_", r"\_").replace("&", r"\&")
        r5 = f"{m['recall@5']:.3f}" if "recall@5" in m else "--"
        mrr = f"{m['mrr']:.3f}" if "mrr" in m else "--"
        tex_lines.append(
            f"{safe_name} & {r5} & {mrr} & {m.get('faithfulness', 0.0):.3f} & "
            f"{m.get('answer_relevance', 0.0):.3f} & {m.get('rouge_l', 0.0):.3f} & "
            f"{m.get('bert_score', 0.0):.3f} & {m.get('claim_support_rate', 0.0):.3f} & "
            f"{m.get('contradiction_rate', 0.0):.3f} & {m.get('abstention_f1', 0.0):.3f} & "
            f"{m.get('latency_sec', 0.0):.2f} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{Benchmark and Ablation Results ({prefix.replace('_', ' ')})}}",
        rf"\label{{tab:{prefix}}}",
        r"\end{table*}",
    ])
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")

    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "markdown": str(md_path),
        "latex": str(tex_path),
    }


if __name__ == "__main__":
    evaluator = BenchmarkEvaluator()
    print("🚀 Running Conflict Benchmark Suite across 4 Baselines & 4 Ablations...\n")
    print(evaluator.print_benchmark_table(include_ablations=True))
