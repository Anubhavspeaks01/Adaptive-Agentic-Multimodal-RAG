"""Ingestion package."""

from ingestion.chunker import ExtractedChunk, chunk_text_blocks
from ingestion.image_extractor import extract_page_figures, extract_pdf_document_figures
from ingestion.metadata import extract_document_metadata
from ingestion.pdf_parser import parse_page_text_blocks, parse_pdf_document_text
from ingestion.pipeline import ingest_pdf
from ingestion.schemas import (
    BoundingBox,
    CanonicalEvidence,
    DocumentMetadata,
    ExtractedDocument,
    ExtractedFigure,
    ExtractedTable,
    ExtractedTextBlock,
    ModalityType,
)
from ingestion.table_extractor import extract_page_tables, extract_pdf_document_tables

__all__ = [
    "ModalityType",
    "BoundingBox",
    "CanonicalEvidence",
    "ExtractedTextBlock",
    "ExtractedTable",
    "ExtractedFigure",
    "DocumentMetadata",
    "ExtractedDocument",
    "ExtractedChunk",
    "extract_document_metadata",
    "parse_page_text_blocks",
    "parse_pdf_document_text",
    "extract_page_tables",
    "extract_pdf_document_tables",
    "extract_page_figures",
    "extract_pdf_document_figures",
    "chunk_text_blocks",
    "ingest_pdf",
]
