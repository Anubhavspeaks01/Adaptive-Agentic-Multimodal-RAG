"""FastAPI Application Server for Adaptive Agentic Multimodal RAG."""

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from backend.schemas.api import (
    AskQueryRequest,
    AskQueryResponse,
    DocumentListResponse,
    IngestionSummaryResponse,
)
from backend.services.ingestion_service import IngestionService
from config.settings import get_settings
from ingestion.schemas import CanonicalEvidence, ExtractedDocument
from verification.base import VerificationStatus

settings = get_settings()

app = FastAPI(
    title="Adaptive Agentic Multimodal RAG API",
    version="0.1.0",
    description="Research-grade Multimodal RAG with Cross-Modal Evidence Verification and Abstention.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ingestion_service = IngestionService()


@app.get("/health")
def health_check():
    """Health and runtime configuration check."""
    return {
        "status": "healthy",
        "service": "Adaptive Agentic Multimodal RAG",
        "version": "0.1.0",
        "environment": settings.environment,
        "models": {
            "embedding": settings.retrieval.embedding.model_name,
            "vlm": settings.generation.model_name,
            "vector_store": settings.retrieval.vector_store.type,
        },
    }


@app.post("/upload", response_model=IngestionSummaryResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """Upload and ingest a PDF document, extracting text, tables, figures, and metadata."""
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
def list_documents():
    """List all ingested documents and their extraction counts."""
    docs = ingestion_service.list_documents()
    return DocumentListResponse(documents=docs)


@app.get("/documents/{document_id}", response_model=ExtractedDocument)
def get_document_details(document_id: str):
    """Retrieve full structured document extraction JSON."""
    doc = ingestion_service.get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
    return doc


@app.get("/evidence/{evidence_id}", response_model=CanonicalEvidence)
def get_evidence_item(evidence_id: str):
    """Retrieve a single canonical evidence item by ID."""
    item = ingestion_service.get_evidence_item(evidence_id)
    if not item:
        raise HTTPException(status_code=404, detail=f"Evidence item '{evidence_id}' not found.")
    return item


@app.post("/ask", response_model=AskQueryResponse)
def ask_question(request: AskQueryRequest):
    """Question answering endpoint (Connects to Agentic Verification in Milestones 2-8)."""
    # Milestone 1 scaffold response
    return AskQueryResponse(
        query=request.query,
        answer=(
            "Milestone 1 (Ingestion & Structured Extraction) is active. "
            "To answer queries, complete Milestone 2 (Retrieval) and Milestone 3 (VLM Generation)."
        ),
        status=VerificationStatus.INSUFFICIENT,
        confidence=0.0,
        claims=[],
        evidence=[],
        detected_conflicts=[],
        iterations_used=0,
        abstained=True,
        metadata={"milestone": "1", "status": "scaffold_ready"},
    )
