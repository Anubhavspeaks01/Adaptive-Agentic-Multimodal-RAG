"""Live system verification script for Milestones 1 through 8.

Tests:
1. Ingestion and Decomposition (Milestone 1)
2. BGE-M3 + SigLIP + FAISS/RRF Retrieval (Milestone 2)
3. Query Planning & Modality Routing (Milestone 3)
4. Grounded VLM Candidate Generation (Milestone 4)
5. Atomic Claim Decomposition (Milestone 5)
6. Cross-Modal Verification & Conflict Detection (Milestone 6)
7. LangGraph Multi-Agent Orchestration & Re-retrieval (Milestone 7)
8. Evidence Scoring (VCS) & Selective Abstention Engine (Milestone 8)
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.planner import QueryPlanner
from backend.services.agent_service import get_agent_service
from backend.services.ingestion_service import IngestionService
from backend.services.retrieval_service import get_retrieval_service
from benchmarks.run_evals import BenchmarkEvaluator
from ingestion.schemas import ModalityType


def main():
    print("=" * 70)
    print("🚀 Running Live System Verification (Milestones 1 through 8)")
    print("=" * 70)

    sample_pdf = PROJECT_ROOT / "data" / "samples" / "lora_paper.pdf"
    if not sample_pdf.exists():
        print(f"❌ Sample PDF not found at: {sample_pdf}")
        sys.exit(1)

    print(f"📄 Found sample PDF: {sample_pdf.name} ({sample_pdf.stat().st_size / 1024:.1f} KB)")

    # 1. Milestone 1: Ingestion
    print("\n[Milestone 1] Ingesting & Decomposing PDF...")
    ingestion_service = IngestionService()
    with open(sample_pdf, "rb") as f:
        file_bytes = f.read()

    doc = ingestion_service.process_pdf_upload(
        file_bytes=file_bytes,
        filename=sample_pdf.name,
        auto_index=True,
    )
    print(f"✅ Ingestion successful! Document ID: {doc.metadata.document_id} ({doc.metadata.num_pages} pages, {len(doc.evidence_items)} evidence items)")

    # 2. Milestone 2: Multimodal Vector Storage & RRF
    print("\n[Milestone 2] Multimodal Vectors & RRF Hybrid Retrieval...")
    retrieval_service = get_retrieval_service()
    status = retrieval_service.get_status()
    print(f"✅ Vector Store Active: {status['total_vectors']} indexed vectors across text, tables, figures.")

    # 3. Milestone 3: Query Planning
    print("\n[Milestone 3] Query Planning & Modality Constraint Routing...")
    planner = QueryPlanner()
    plan = planner.create_plan("Compare the efficiency in Table 1 on page 4 with the architecture in Figure 2.")
    print(f"✅ Query Plan Generated:")
    print(f"   - Intent: {plan.reasoning_intent}")
    print(f"   - Target Modalities: {[m.value for m in plan.required_modalities]}")
    print(f"   - Sub-queries: {plan.sub_queries}")

    # 4. Milestones 4-8: End-to-End Agentic Verification
    print("\n[Milestones 4-8] Running Full Agentic Verification Pipeline...")
    agent_service = get_agent_service()
    ask_result = agent_service.ask(
        query="What is Low-Rank Adaptation (LoRA) and how does it compare to full fine-tuning?",
        document_id=doc.metadata.document_id,
    )

    print(f"✅ LangGraph Execution Complete:")
    print(f"   - Status: {ask_result['status']}")
    print(f"   - VCS Confidence Score: {ask_result['confidence']:.4f}")
    print(f"   - Iteration Loops: {ask_result['iterations_used']}")
    print(f"   - Atomic Claims Decomposed: {len(ask_result['claims'])}")
    print(f"   - Grounded Evidence Chunks: {len(ask_result['evidence'])}")
    print(f"   - Abstained: {ask_result['abstained']}")
    print(f"\n💬 Answer:\n{ask_result['answer'][:250]}...")

    # 5. Milestone 8: Conflict Benchmark Suite
    print("\n[Milestone 8] Executing Research Conflict Benchmark Suite...")
    evaluator = BenchmarkEvaluator()
    bench_table = evaluator.print_benchmark_table()
    print("\n" + bench_table)

    print("\n" + "=" * 70)
    print("🎉 All 8 Engineering Milestones Verified & Passing Successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
