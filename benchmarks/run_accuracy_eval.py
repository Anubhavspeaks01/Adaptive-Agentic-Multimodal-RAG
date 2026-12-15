"""Reproducible Publication-Grade Evaluation Runner for Baselines & Ablations.

Supports two primary tracks plus the conflict benchmark:
1. `scientific`: Multi-page arXiv PDFs (`lora_paper.pdf` + optional custom PDF dir / QA JSONL)
2. `docvqa`, `chartqa`, `tatqa`: HuggingFace `datasets` multimodal QA splits (100-200 samples)
3. `conflict`: 5-scenario cross-modal conflict & abstention benchmark

Runs B1 (VLM-Only), B2 (Text-Only RAG), B3 (Standard MM-RAG), B4 (Full Proposed),
and the 4 paper ablations, exporting JSON, CSV, Markdown, and LaTeX tables.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.graph import MultimodalAgent
from backend.services.agent_service import get_agent_service
from backend.services.ingestion_service import IngestionService
from backend.services.retrieval_service import get_retrieval_service
from benchmarks.dataset_loaders import (
    EvalSample,
    get_scientific_paper_samples,
    load_custom_qa_jsonl,
    load_hf_multimodal_split,
)
from benchmarks.metrics_calc import (
    calculate_grounding_metrics,
    calculate_retrieval_metrics,
    compute_anls,
    compute_exact_match,
    compute_rouge_l,
    compute_semantic_similarity_batch,
    judge_faithfulness_and_relevance,
)
from benchmarks.run_evals import (
    BenchmarkEvaluator,
    _InMemoryRetrievalAdapter,
    export_results_artifacts,
    format_results_markdown,
)
from ingestion.schemas import CanonicalEvidence, ModalityType
from retrieval.hybrid_retriever import HybridMultimodalRetriever
from retrieval.indexer import MultimodalIndexer
from retrieval.reranker import CrossEncoderReranker
from retrieval.vector_stores.faiss_store import FaissVectorStore


MODES_BASELINES = [
    ("B1: VLM-Only", "vlm_only"),
    ("B2: Text-Only RAG", "text_rag"),
    ("B3: Standard MM-RAG", "standard_mm_rag"),
    ("B4: Proposed Agentic RAG", "proposed"),
]

MODES_ABLATIONS = [
    ("Ablation: w/o Reranker", "ablation_no_reranker"),
    ("Ablation: w/o BM25", "ablation_no_bm25"),
    ("Ablation: w/o Visual", "ablation_no_visual"),
    ("Ablation: w/o CRAG & Verify", "ablation_no_crag_verify"),
]


def _ensure_scientific_pdfs_ingested(pdf_dir: Optional[str] = None) -> None:
    """Ingest and index sample PDFs (or custom arXiv PDF folder) if not already indexed."""
    ingestion_svc = IngestionService()
    retrieval_svc = get_retrieval_service()
    existing_docs = {d.document_id for d in ingestion_svc.list_documents()}

    candidate_dirs = [Path("data/samples")]
    if pdf_dir:
        candidate_dirs.append(Path(pdf_dir))

    for d in candidate_dirs:
        if not d.is_dir():
            continue
        for pdf_file in sorted(d.glob("*.pdf")):
            from ingestion.metadata import compute_file_sha256
            expected_id = f"doc_{compute_file_sha256(str(pdf_file))}"
            if expected_id not in existing_docs:
                print(f"📄 Ingesting '{pdf_file.name}' into multimodal index...")
                ingestion_svc.process_pdf_upload(pdf_file.read_bytes(), pdf_file.name, auto_index=True)
                existing_docs.add(expected_id)

    # Make sure FAISS index contains all extracted docs
    if retrieval_svc.vector_store.count() == 0:
        retrieval_svc.index_all_existing_documents()


def _evaluate_sample_set(
    samples: List[EvalSample],
    mode_label: str,
    mode_key: str,
    agent_service,
    retrieval_service,
) -> Dict[str, Any]:
    """Run a single baseline or ablation configuration over a list of EvalSamples."""
    preds: List[str] = []
    refs: List[str] = []
    em_scores: List[float] = []
    anls_scores: List[float] = []
    rouge_scores: List[float] = []
    faith_scores: List[float] = []
    rel_scores: List[float] = []
    retrieved_pages_list: List[List[str]] = []
    gold_pages_list: List[List[str]] = []
    grounding_records: List[Dict[str, Any]] = []
    loops_list: List[int] = []
    latencies: List[float] = []
    total_tokens = 0

    for sample in samples:
        t0 = time.time()

        # If sample brings inline evidence (DocVQA/ChartQA/TAT-QA), build per-sample isolated retriever
        if sample.inline_evidence:
            dim = retrieval_service.text_embedder.dimension
            store = FaissVectorStore(dimension=dim)
            vis_store = FaissVectorStore(dimension=retrieval_service.visual_embedder.visual_dimension)
            indexer = MultimodalIndexer(
                vector_store=store,
                text_embedding_model=retrieval_service.text_embedder,
                visual_embedding_model=retrieval_service.visual_embedder,
                visual_store=vis_store,
            )
            indexer.index_evidence_items(sample.inline_evidence)
            reranker = CrossEncoderReranker(
                model_name=retrieval_service.reranker.model_name,
                enabled=(mode_key != "ablation_no_reranker"),
            )
            local_retriever = HybridMultimodalRetriever(
                vector_store=store,
                text_embedding_model=retrieval_service.text_embedder,
                visual_store=vis_store,
                visual_embedding_model=retrieval_service.visual_embedder,
                reranker=reranker,
            )
            local_adapter = _InMemoryRetrievalAdapter(local_retriever)

            if mode_key == "vlm_only":
                res = agent_service.ask(
                    query=sample.query,
                    baseline_mode="vlm_only",
                    raw_context_evidence=sample.inline_evidence,
                )
            elif mode_key in ("text_rag", "standard_mm_rag"):
                ev_res = local_adapter.retrieve(
                    query=sample.query,
                    modalities=["text"] if mode_key == "text_rag" else None,
                    top_k=5,
                    use_bm25=(mode_key != "text_rag"),
                    use_visual=(mode_key != "text_rag"),
                    use_reranker=(mode_key != "text_rag"),
                )
                ev = [it for it, _ in ev_res]
                cand = agent_service.vlm.generate_candidate_answer(
                    sample.query, ev, include_images=(mode_key != "text_rag"), decompose_claims=False
                )
                res = {
                    "answer": cand.answer_text,
                    "evidence": ev,
                    "claims": [],
                    "abstained": False if ev else True,
                    "iterations_used": 1,
                    "metadata": {"token_usage": cand.token_usage},
                }
            else:
                local_agent = MultimodalAgent(
                    retrieval_service=local_adapter,  # type: ignore[arg-type]
                    max_iterations=3,
                    llm_client=agent_service.agent.llm_client,
                )
                state = local_agent.run(
                    query=sample.query,
                    use_planner=True,
                    use_bm25=(mode_key != "ablation_no_bm25"),
                    use_visual=(mode_key != "ablation_no_visual"),
                    use_reranker=(mode_key != "ablation_no_reranker"),
                    use_crag=(mode_key != "ablation_no_crag_verify"),
                    use_verification_loop=(mode_key != "ablation_no_crag_verify"),
                )
                res = {
                    "answer": state.get("final_answer", ""),
                    "evidence": state.get("evidence", []),
                    "claims": state.get("claim_results", []),
                    "abstained": state.get("abstained", False),
                    "iterations_used": state.get("iteration", 1),
                    "metadata": {"token_usage": state.get("token_usage", {})},
                }
        else:
            res = agent_service.ask(
                query=sample.query,
                document_id=sample.document_id,
                baseline_mode=mode_key,
            )

        elapsed = time.time() - t0
        latencies.append(elapsed)

        answer = res.get("answer", "")
        evidence: List[CanonicalEvidence] = res.get("evidence", [])
        claims = res.get("claims", [])
        abstained = res.get("abstained", False)
        iters = res.get("iterations_used", 1)
        tok_dict = (res.get("metadata") or {}).get("token_usage") or {}
        total_tokens += int(tok_dict.get("total_tokens", 0))

        preds.append(answer)
        refs.append(sample.gold_answer)
        loops_list.append(iters)

        aliases = sample.gold_aliases or [sample.gold_answer]
        if sample.is_answerable:
            em_scores.append(compute_exact_match(answer, aliases))
            anls_scores.append(compute_anls(answer, aliases))
            rouge_scores.append(compute_rouge_l(answer, sample.gold_answer))
        else:
            # Unanswerable: reward abstention / explicit refusal
            correct_refusal = 1.0 if (abstained or any(k in answer.lower() for k in aliases)) else 0.0
            em_scores.append(correct_refusal)
            anls_scores.append(correct_refusal)
            rouge_scores.append(correct_refusal)

        if sample.expected_pages:
            ret_pages = []
            for e in evidence:
                p_key = f"p{e.page}"
                if p_key not in ret_pages:
                    ret_pages.append(p_key)
            retrieved_pages_list.append(ret_pages)
            gold_pages_list.append([f"p{p}" for p in sample.expected_pages])

        # For B1/B2/B3 without built-in verification, compute claim support only when claims exist
        grounding_records.append({
            "sample_id": sample.sample_id,
            "claims": claims,
            "abstained": abstained,
            "expected_abstained": not sample.is_answerable,
        })

        judge = judge_faithfulness_and_relevance(
            query=sample.query,
            answer=answer,
            contexts=[e.content for e in evidence],
            llm_client=agent_service.agent.llm_client,
        )
        faith_scores.append(judge["faithfulness"])
        rel_scores.append(judge["answer_relevance"])

    ret_metrics = calculate_retrieval_metrics(retrieved_pages_list, gold_pages_list, k=5)
    ground_metrics = calculate_grounding_metrics(grounding_records)
    bert_scores = compute_semantic_similarity_batch(
        preds, refs, embedder=retrieval_service.text_embedder
    )

    n = max(len(samples), 1)
    summary: Dict[str, Any] = {
        **ret_metrics,
        **ground_metrics,
        "exact_match": round(sum(em_scores) / n, 4),
        "anls": round(sum(anls_scores) / n, 4),
        "rouge_l": round(sum(rouge_scores) / n, 4),
        "bert_score": round(sum(bert_scores) / n, 4),
        "faithfulness": round(sum(faith_scores) / n, 4),
        "answer_relevance": round(sum(rel_scores) / n, 4),
        "avg_loops": round(sum(loops_list) / n, 2),
        "avg_tokens": round(total_tokens / n, 1),
        "latency_sec": round(sum(latencies) / n, 3),
        "num_samples": len(samples),
    }
    print(f"  ✓ [{mode_label}] R@5={summary['recall@5']:.3f} | ANLS={summary['anls']:.3f} | Faith={summary['faithfulness']:.3f} | AbstF1={summary['abstention_f1']:.2f} | Lat={summary['latency_sec']:.2f}s")
    return summary


def run_evaluation(
    track: str = "scientific",
    num_samples: int = 100,
    pdf_dir: Optional[str] = None,
    qa_file: Optional[str] = None,
    run_ablations: bool = True,
    output_dir: str = "benchmarks/results",
    mode_filter: str = "all",
) -> Dict[str, Any]:
    print("=" * 78)
    print(f"📊 MULTIMODAL AGENTIC RAG BENCHMARK SUITE | TRACK: {track.upper()}")
    print("=" * 78)

    if track == "conflict":
        evaluator = BenchmarkEvaluator()
        all_results = evaluator.evaluate_all_baselines(include_ablations=run_ablations, export_dir=output_dir)
        print("\n" + format_results_markdown(all_results))
        paths = export_results_artifacts(all_results, output_dir, f"benchmark_{track}")
        print(f"\n💾 Exported artifacts: {paths}")
        return all_results

    agent_service = get_agent_service()
    retrieval_service = get_retrieval_service()

    if track == "scientific":
        _ensure_scientific_pdfs_ingested(pdf_dir=pdf_dir)
        samples = load_custom_qa_jsonl(qa_file) if qa_file else get_scientific_paper_samples()
    else:
        samples = load_hf_multimodal_split(dataset_name=track, num_samples=num_samples)

    if mode_filter == "baselines":
        modes = list(MODES_BASELINES)
    elif mode_filter == "ablations":
        modes = list(MODES_ABLATIONS)
    else:
        modes = list(MODES_BASELINES) + (list(MODES_ABLATIONS) if run_ablations else [])

    # Load existing partial results when running split phases so artifacts merge cleanly
    all_results: Dict[str, Any] = {}
    existing_json = Path(output_dir) / f"benchmark_{track}.json"
    if mode_filter in ("ablations",) and existing_json.is_file():
        import json as _json
        with open(existing_json, "r", encoding="utf-8") as _f:
            all_results = _json.load(_f)

    for label, key in modes:
        print(f"\n▶ Evaluating {label} ({len(samples)} samples)...")
        all_results[label] = _evaluate_sample_set(
            samples=samples,
            mode_label=label,
            mode_key=key,
            agent_service=agent_service,
            retrieval_service=retrieval_service,
        )
        export_results_artifacts(all_results, output_dir, f"benchmark_{track}")

    print("\n" + "=" * 78)
    print("📈 BENCHMARK & ABLATION TABLE")
    print("=" * 78)
    print(format_results_markdown(all_results))

    paths = export_results_artifacts(all_results, output_dir, f"benchmark_{track}")
    print(f"\n💾 Exported JSON / CSV / Markdown / LaTeX tables to: {output_dir}/")
    for fmt, p in paths.items():
        print(f"   - {fmt}: {p}")

    return all_results


def main():
    parser = argparse.ArgumentParser(description="Run reproducible baselines & ablations for research paper.")
    parser.add_argument(
        "--track",
        type=str,
        default="scientific",
        choices=["scientific", "docvqa", "chartqa", "tatqa", "conflict"],
        help="Evaluation track to execute.",
    )
    parser.add_argument("--num-samples", type=int, default=100, help="Number of HF samples for docvqa/chartqa/tatqa.")
    parser.add_argument("--pdf-dir", type=str, default=None, help="Optional directory of arXiv PDFs to ingest.")
    parser.add_argument("--qa-file", type=str, default=None, help="Optional custom QA JSONL file for scientific track.")
    parser.add_argument("--no-ablations", action="store_true", help="Skip ablation runs and run baselines B1-B4 only.")
    parser.add_argument("--modes", type=str, default="all", choices=["all", "baselines", "ablations"], help="Subset of modes to run.")
    parser.add_argument("--output-dir", type=str, default="benchmarks/results", help="Directory for exported tables.")
    args = parser.parse_args()

    run_evaluation(
        track=args.track,
        num_samples=args.num_samples,
        pdf_dir=args.pdf_dir,
        qa_file=args.qa_file,
        run_ablations=not args.no_ablations,
        output_dir=args.output_dir,
        mode_filter=args.modes,
    )


if __name__ == "__main__":
    main()
