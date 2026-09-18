"""Integration tests for the end-to-end ingestion pipeline."""

import io
from pathlib import Path
import fitz
from PIL import Image, ImageDraw
import pytest
from ingestion.pipeline import ingest_pdf
from ingestion.schemas import ModalityType


@pytest.fixture
def multimodal_pdf(tmp_path: Path) -> str:
    pdf_path = tmp_path / "multimodal_report.pdf"
    doc = fitz.open()

    # Page 1: Text and Figure
    page1 = doc.new_page(width=612, height=792)
    page1.insert_text((54, 60), "Annual Technical and Financial Report", fontsize=18)
    page1.insert_text((54, 100), "1. Executive Summary", fontsize=14)
    page1.insert_text(
        (54, 130),
        "In FY2024, our revenue reached $64M, representing 12% year-over-year expansion.",
        fontsize=10,
    )

    # Insert Image
    img = Image.new("RGB", (150, 100), color=(100, 150, 200))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 140, 90], fill=(240, 240, 240))
    img_bytes = io.BytesIO()
    img.save(img_bytes, format="PNG")
    page1.insert_image(fitz.Rect(54, 180, 254, 300), stream=img_bytes.getvalue())
    page1.insert_text((54, 320), "Figure 1: Revenue growth comparison by quarter.", fontsize=10)

    # Page 2: Table
    page2 = doc.new_page(width=612, height=792)
    page2.insert_text((54, 60), "2. Financial Statements", fontsize=14)
    page2.insert_text((54, 90), "Table 1: FY2024 Revenue Breakdown", fontsize=11)

    # Table grid
    x0, y0, x1, y1 = 54, 110, 450, 220
    page2.draw_rect(fitz.Rect(x0, y0, x1, y1), color=(0, 0, 0), width=1)
    page2.draw_line(fitz.Point(x0, 140), fitz.Point(x1, 140), color=(0, 0, 0), width=1)
    page2.draw_line(fitz.Point(200, y0), fitz.Point(200, y1), color=(0, 0, 0), width=1)

    page2.insert_text((60, 130), "Segment", fontsize=10)
    page2.insert_text((210, 130), "Revenue ($M)", fontsize=10)
    page2.insert_text((60, 170), "Enterprise", fontsize=10)
    page2.insert_text((210, 170), "45.0", fontsize=10)
    page2.insert_text((60, 200), "Consumer", fontsize=10)
    page2.insert_text((210, 200), "19.0", fontsize=10)

    doc.save(str(pdf_path))
    doc.close()
    return str(pdf_path)


def test_end_to_end_ingestion(multimodal_pdf: str, tmp_path: Path):
    out_dir = tmp_path / "extracted"
    fig_dir = tmp_path / "figures"

    extracted_doc = ingest_pdf(
        pdf_path=multimodal_pdf,
        output_dir=str(out_dir),
        figures_dir=str(fig_dir),
        document_id="doc_fy24_test",
    )

    assert extracted_doc.metadata.document_id == "doc_fy24_test"
    assert extracted_doc.metadata.num_pages == 2
    assert len(extracted_doc.figures) >= 1
    assert len(extracted_doc.tables) >= 1
    assert len(extracted_doc.evidence_items) >= 3

    # Check evidence modalities presence
    modalities = {e.modality for e in extracted_doc.evidence_items}
    assert ModalityType.TEXT in modalities
    assert ModalityType.IMAGE in modalities
    assert ModalityType.TABLE in modalities

    # Verify JSON persistence
    saved_json = out_dir / "doc_fy24_test.json"
    assert saved_json.is_file()
