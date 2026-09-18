"""Unit tests for layout-aware PDF text parsing."""

from pathlib import Path
import fitz
import pytest
from ingestion.pdf_parser import parse_pdf_document_text


@pytest.fixture
def sample_pdf(tmp_path: Path) -> str:
    pdf_path = tmp_path / "test_paper.pdf"
    doc = fitz.open()

    # Page 1: Title and Introduction
    page1 = doc.new_page(width=612, height=792)
    page1.insert_text((54, 70), "Adaptive Multimodal RAG Research", fontsize=20)
    page1.insert_text((54, 120), "1. Introduction", fontsize=14)
    page1.insert_text(
        (54, 150),
        "This paper proposes a framework for hallucination-resistant document question answering. "
        "We verify claims across text, tables, and charts.",
        fontsize=10,
    )

    # Page 2: Methodology Section
    page2 = doc.new_page(width=612, height=792)
    page2.insert_text((54, 70), "2. Methodology", fontsize=14)
    page2.insert_text(
        (54, 100),
        "Our architecture decouples candidate drafting from claim-level cross-modal verification.",
        fontsize=10,
    )

    doc.save(str(pdf_path))
    doc.close()
    return str(pdf_path)


def test_parse_pdf_document_text(sample_pdf: str):
    blocks = parse_pdf_document_text(sample_pdf)
    assert len(blocks) >= 3

    # Check page numbers
    pages = [b.page for b in blocks]
    assert 1 in pages
    assert 2 in pages

    # Check section detection
    intro_block = next((b for b in blocks if "1. Introduction" in b.text), None)
    assert intro_block is not None
    assert intro_block.is_heading is True

    # Check section propagation
    p2_text_block = next((b for b in blocks if "architecture decouples" in b.text), None)
    assert p2_text_block is not None
    assert p2_text_block.section == "2. Methodology"
    assert p2_text_block.page == 2
    assert p2_text_block.bounding_box.page_width == 612.0
