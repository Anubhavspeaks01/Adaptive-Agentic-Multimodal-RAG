"""Unit tests for context-aware hierarchical text chunking."""

from ingestion.chunker import chunk_text_blocks
from ingestion.schemas import BoundingBox, ExtractedTextBlock


def test_chunk_text_blocks_preserves_page_and_section():
    # 3 blocks on page 1, 1 block on page 2
    blocks = [
        ExtractedTextBlock(
            block_id="p1_txt_001",
            page=1,
            text="First sentence in section one. " * 10,
            section="1. Overview",
            bounding_box=BoundingBox(x0=50, y0=50, x1=200, y1=100, page_width=612, page_height=792),
        ),
        ExtractedTextBlock(
            block_id="p1_txt_002",
            page=1,
            text="Second sentence in section one. " * 10,
            section="1. Overview",
            bounding_box=BoundingBox(x0=50, y0=110, x1=200, y1=180, page_width=612, page_height=792),
        ),
        ExtractedTextBlock(
            block_id="p1_txt_003",
            page=1,
            text="New section content starts here. " * 10,
            section="2. Architecture",
            bounding_box=BoundingBox(x0=50, y0=200, x1=200, y1=280, page_width=612, page_height=792),
        ),
        ExtractedTextBlock(
            block_id="p2_txt_001",
            page=2,
            text="Page two text content. " * 10,
            section="2. Architecture",
            bounding_box=BoundingBox(x0=50, y0=50, x1=200, y1=100, page_width=612, page_height=792),
        ),
    ]

    chunks = chunk_text_blocks(blocks, document_id="doc_test", max_words=100, overlap_words=10)

    # Chunks should exist for page 1 and page 2
    pages = [c.page for c in chunks]
    assert 1 in pages
    assert 2 in pages

    # Chunk on page 2 must only have page 2 content
    p2_chunk = next(c for c in chunks if c.page == 2)
    assert p2_chunk.document_id == "doc_test"
    assert "Page two text" in p2_chunk.text
    assert p2_chunk.bounding_box.page_height == 792.0

    # Ensure union bounding box covers page 1 blocks properly
    p1_first_chunk = chunks[0]
    assert p1_first_chunk.bounding_box.y0 == 50.0
    assert p1_first_chunk.bounding_box.y1 >= 100.0
