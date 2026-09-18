"""Unit tests for Canonical Evidence and Ingestion schemas."""

import pytest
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


def test_bounding_box_properties():
    box = BoundingBox(x0=50.0, y0=100.0, x1=250.0, y1=300.0, page_width=612.0, page_height=792.0)
    assert box.width == 200.0
    assert box.height == 200.0
    assert box.coordinates == [50.0, 100.0, 250.0, 300.0]


def test_canonical_evidence_serialization():
    evidence = CanonicalEvidence(
        evidence_id="doc1_p1_txt_001",
        document_id="doc1",
        modality=ModalityType.TEXT,
        page=1,
        section="1. Introduction",
        content="This is the introduction text.",
        bounding_box=BoundingBox(x0=10, y0=20, x1=100, y1=200),
    )

    data = evidence.model_dump()
    assert data["evidence_id"] == "doc1_p1_txt_001"
    assert data["modality"] == "text"
    assert data["page"] == 1

    # Roundtrip validation
    restored = CanonicalEvidence.model_validate(data)
    assert restored.evidence_id == evidence.evidence_id
    assert restored.content == evidence.content


def test_extracted_document_validation():
    meta = DocumentMetadata(
        document_id="doc_test_123",
        filename="paper.pdf",
        num_pages=5,
    )
    doc = ExtractedDocument(
        metadata=meta,
        text_blocks=[],
        tables=[],
        figures=[],
        evidence_items=[],
    )
    assert doc.metadata.document_id == "doc_test_123"
    assert doc.metadata.is_scanned is False
