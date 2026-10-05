"""Ingestion business logic service for API layer."""

import json
import logging
from pathlib import Path
from typing import List, Optional
from config.settings import get_settings
from ingestion.pipeline import ingest_pdf
from ingestion.schemas import CanonicalEvidence, ExtractedDocument
from backend.schemas.api import IngestionSummaryResponse
from backend.services.retrieval_service import get_retrieval_service

logger = logging.getLogger(__name__)


class IngestionService:
    def __init__(self):
        self.settings = get_settings()

    def process_pdf_upload(
        self, file_bytes: bytes, filename: str, auto_index: bool = True
    ) -> ExtractedDocument:
        """Save uploaded PDF, execute ingestion pipeline, and index into vector store."""
        uploads_dir = Path(self.settings.paths.uploads)
        uploads_dir.mkdir(parents=True, exist_ok=True)
        save_path = uploads_dir / filename

        with open(save_path, "wb") as f:
            f.write(file_bytes)

        extracted_doc = ingest_pdf(
            pdf_path=str(save_path),
            output_dir=self.settings.paths.extracted,
            figures_dir=self.settings.paths.figures,
        )

        if auto_index:
            try:
                retrieval_service = get_retrieval_service()
                retrieval_service.index_document(extracted_doc)
                logger.info(f"Auto-indexed {len(extracted_doc.evidence_items)} evidence units for {filename}")
            except Exception as e:
                logger.warning(f"Auto-indexing failed for {filename}: {e}")

        return extracted_doc

    def list_documents(self) -> List[IngestionSummaryResponse]:
        """List all ingested documents from the extracted JSON cache."""
        extracted_dir = Path(self.settings.paths.extracted)
        summaries: List[IngestionSummaryResponse] = []

        if not extracted_dir.is_dir():
            return summaries

        for file_path in sorted(extracted_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                meta = data.get("metadata", {})
                summaries.append(
                    IngestionSummaryResponse(
                        document_id=meta.get("document_id", file_path.stem),
                        filename=meta.get("filename", file_path.name),
                        num_pages=meta.get("num_pages", 0),
                        num_text_blocks=len(data.get("text_blocks", [])),
                        num_tables=len(data.get("tables", [])),
                        num_figures=len(data.get("figures", [])),
                        num_evidence_items=len(data.get("evidence_items", [])),
                        is_scanned=meta.get("is_scanned", False),
                        ingestion_timestamp=meta.get("ingestion_timestamp", ""),
                    )
                )
            except Exception:
                continue

        return summaries

    def get_document(self, document_id: str) -> Optional[ExtractedDocument]:
        """Load full extracted document model."""
        json_path = Path(self.settings.paths.extracted) / f"{document_id}.json"
        if not json_path.is_file():
            return None
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return ExtractedDocument.model_validate(data)

    def delete_document(self, document_id: str) -> bool:
        """Delete document from extracted JSON storage, figures, uploads, and vector store."""
        json_path = Path(self.settings.paths.extracted) / f"{document_id}.json"
        doc = self.get_document(document_id)

        # 1. Clean up from vector store
        try:
            retrieval_service = get_retrieval_service()
            retrieval_service.delete_document(document_id)
        except Exception as e:
            logger.warning(f"Failed to delete vector embeddings for {document_id}: {e}")

        # 2. Clean up extracted JSON file
        deleted = False
        if json_path.is_file():
            json_path.unlink(missing_ok=True)
            deleted = True

        # 3. Clean up figures associated with this document
        figures_dir = Path(self.settings.paths.figures)
        if figures_dir.is_dir():
            for fig_file in figures_dir.glob(f"{document_id}_*"):
                fig_file.unlink(missing_ok=True)

        # 4. Clean up raw uploaded file if found
        if doc and doc.metadata and doc.metadata.filename:
            raw_pdf = Path(self.settings.paths.uploads) / doc.metadata.filename
            if raw_pdf.is_file():
                raw_pdf.unlink(missing_ok=True)

        return deleted

    def get_evidence_item(self, evidence_id: str) -> Optional[CanonicalEvidence]:
        """Retrieve a specific evidence item by its ID across all ingested documents."""
        extracted_dir = Path(self.settings.paths.extracted)
        if not extracted_dir.is_dir():
            return None

        for file_path in extracted_dir.glob("*.json"):
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data.get("evidence_items", []):
                if item.get("evidence_id") == evidence_id:
                    return CanonicalEvidence.model_validate(item)
        return None
