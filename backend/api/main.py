"""FastAPI Application Server for Adaptive Agentic Multimodal RAG."""

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from backend.schemas.api import (
    AskQueryRequest,
    AskQueryResponse,
    BenchmarkResponse,
    DocumentListResponse,
    IndexDocumentResponse,
    IngestionSummaryResponse,
    PlanQueryRequest,
    PlanQueryResponse,
    RetrieveRequest,
    RetrieveResponse,
    SearchResultItem,
    VerifyClaimsRequest,
    VerifyClaimsResponse,
)
from backend.services.agent_service import get_agent_service
from backend.services.ingestion_service import IngestionService
from backend.services.retrieval_service import get_retrieval_service
from config.settings import get_settings
from ingestion.schemas import CanonicalEvidence, ExtractedDocument
from verification.base import VerificationStatus

settings = get_settings()

app = FastAPI(
    title="Adaptive Agentic Multimodal RAG API",
    version="1.0.0",
    description="Research-grade Multimodal RAG with Cross-Modal Evidence Verification and Selective Abstention (Milestones 1-8 Active).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ingestion_service = IngestionService()
retrieval_service = get_retrieval_service()
agent_service = get_agent_service()


@app.get("/health")
def health_check():
    """Health and runtime configuration check for all active milestones."""
    status = retrieval_service.get_status()
    return {
        "status": "healthy",
        "service": "Adaptive Agentic Multimodal RAG",
        "version": "1.0.0",
        "milestones_active": [
            "Milestone 1: PDF Ingestion & Structured Multimodal Extraction",
            "Milestone 2: Multimodal Embedding & Hybrid Vector Storage (BGE-M3 + SigLIP + FAISS/RRF)",
            "Milestone 3: Query Planning & Modality Constraint Routing",
            "Milestone 4: Grounded Candidate Answer Generation (VLM)",
            "Milestone 5: Atomic Claim Decomposition & Attribution",
            "Milestone 6: Cross-Modal Evidence Verification & Conflict Detection",
            "Milestone 7: Agentic Re-Retrieval & Failure Diagnosis (LangGraph)",
            "Milestone 8: Evidence Scoring (VCS), Selective Abstention & Benchmark Suite",
        ],
        "environment": settings.environment,
        "models": {
            "embedding": settings.retrieval.embedding.model_name,
            "vlm": settings.generation.model_name,
            "vector_store": settings.retrieval.vector_store.type,
        },
        "vector_index": status,
    }


@app.post("/upload", response_model=IngestionSummaryResponse)
@app.post("/api/documents/upload", response_model=IngestionSummaryResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """Upload and ingest a PDF document, chunking, and auto-indexing into vector store."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    extracted_doc = ingestion_service.process_pdf_upload(content, file.filename)
    return IngestionSummaryResponse(
        document_id=extracted_doc.metadata.document_id,
        filename=extracted_doc.metadata.filename,
        num_pages=extracted_doc.metadata.num_pages,
        num_text_blocks=len(extracted_doc.text_blocks),
        num_tables=len(extracted_doc.tables),
        num_figures=len(extracted_doc.figures),
        num_evidence_items=len(extracted_doc.evidence_items),
        is_scanned=extracted_doc.metadata.is_scanned,
        ingestion_timestamp=extracted_doc.metadata.ingestion_timestamp,
    )


@app.get("/documents", response_model=DocumentListResponse)
@app.get("/api/documents", response_model=DocumentListResponse)
def list_documents():
    """List all ingested documents and their extraction counts."""
    docs = ingestion_service.list_documents()
    return DocumentListResponse(documents=docs)


@app.get("/documents/{document_id}", response_model=ExtractedDocument)
@app.get("/api/documents/{document_id}", response_model=ExtractedDocument)
def get_document_details(document_id: str):
    """Retrieve full structured document extraction JSON."""
    doc = ingestion_service.get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
    return doc


@app.delete("/documents/{document_id}")
@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str):
    """Delete document from extracted JSON storage, figures, uploads, and vector index."""
    deleted = ingestion_service.delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
    return {"status": "success", "message": f"Document '{document_id}' successfully deleted."}


@app.get("/evidence/{evidence_id}", response_model=CanonicalEvidence)
def get_evidence_item(evidence_id: str):
    """Retrieve a single canonical evidence item by ID."""
    item = ingestion_service.get_evidence_item(evidence_id)
    if not item:
        raise HTTPException(status_code=404, detail=f"Evidence item '{evidence_id}' not found.")
    return item


@app.post("/index/{document_id}", response_model=IndexDocumentResponse)
def index_document(document_id: str):
    """Index an already ingested document into the vector store (Milestone 2)."""
    counts = retrieval_service.index_document_by_id(document_id)
    if counts is None:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
    return IndexDocumentResponse(
        document_id=document_id,
        indexed_counts=counts,
        total_indexed=counts.get("total", 0),
    )


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve_evidence(request: RetrieveRequest):
    """Hybrid multimodal vector retrieval using BGE-M3, SigLIP layout embeddings, and RRF fusion (Milestone 2)."""
    raw_results = retrieval_service.retrieve(
        query=request.query,
        document_id=request.document_id,
        modalities=request.modalities,
        target_pages=request.target_pages,
        top_k=request.top_k,
    )

    items = []
    for rank, (ev, score) in enumerate(raw_results, start=1):
        items.append(
            SearchResultItem(
                evidence=ev,
                score=score,
                rank=rank,
                modality=ev.modality.value if hasattr(ev.modality, "value") else str(ev.modality),
            )
        )

    return RetrieveResponse(
        query=request.query,
        document_id=request.document_id,
        total_results=len(items),
        results=items,
    )


@app.post("/plan", response_model=PlanQueryResponse)
def plan_query(request: PlanQueryRequest):
    """Analyze query and compile structured query plan (Milestone 3)."""
    plan_dict = agent_service.plan_query(request.query)
    return PlanQueryResponse(plan=plan_dict)


@app.post("/verify", response_model=VerifyClaimsResponse)
def verify_claims(request: VerifyClaimsRequest):
    """Directly verify atomic claims against evidence pool and detect conflicts (Milestones 5 & 6)."""
    claim_results = agent_service.verifier.verify_claims(request.claims, request.evidence)
    conflicts = agent_service.conflict_detector.detect_conflicts(request.evidence, request.claims)
    vcs_score, _ = agent_service.scorer.calculate_vcs(claim_results, request.evidence, conflicts)
    eval_outcome = agent_service.abstention_engine.evaluate(
        vcs_score=vcs_score,
        candidate_answer=None,
        claims=request.claims,
        claim_results=claim_results,
        conflicts=conflicts,
        evidence=request.evidence,
    )

    return VerifyClaimsResponse(
        results=claim_results,
        conflicts=conflicts,
        vcs_score=vcs_score,
        abstained=eval_outcome["abstained"],
    )


@app.post("/ask", response_model=AskQueryResponse)
def ask_question(request: AskQueryRequest):
    """Full Agentic Question Answering with LangGraph, Cross-Modal Verification, and Abstention (Milestones 1-8)."""
    result = agent_service.ask(
        query=request.query,
        document_id=request.document_id,
        baseline_mode=request.baseline_mode or "proposed",
    )

    status_str = result["status"]
    try:
        status_enum = VerificationStatus(status_str)
    except ValueError:
        status_enum = VerificationStatus.SUPPORTED if not result.get("abstained") else VerificationStatus.INSUFFICIENT

    return AskQueryResponse(
        query=result["query"],
        answer=result["answer"],
        status=status_enum,
        confidence=result["confidence"],
        claims=result.get("claims", []),
        evidence=result.get("evidence", []),
        detected_conflicts=result.get("detected_conflicts", []),
        iterations_used=result.get("iterations_used", 1),
        abstained=result.get("abstained", False),
        metadata=result.get("metadata", {}),
    )


@app.get("/benchmark", response_model=BenchmarkResponse)
def run_benchmark():
    """Run live conflict benchmark evaluation across all 4 baselines (Milestone 8)."""
    metrics = agent_service.run_benchmark()
    return BenchmarkResponse(baselines=metrics)
