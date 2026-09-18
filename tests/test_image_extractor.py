"""Unit tests for figure and image extraction."""

import io
from pathlib import Path
import fitz
from PIL import Image, ImageDraw
import pytest
from ingestion.image_extractor import extract_pdf_document_figures


@pytest.fixture
def pdf_with_figure(tmp_path: Path) -> str:
    pdf_path = tmp_path / "figure_test.pdf"

    # Create a synthetic PIL image (200x150) with color bars
    img = Image.new("RGB", (200, 150), color=(73, 109, 137))
    d = ImageDraw.Draw(img)
    d.rectangle([(20, 20), (180, 130)], fill=(255, 255, 255), outline=(0, 0, 0))
    img_bytes = io.BytesIO()
    img.save(img_bytes, format="PNG")
    img_data = img_bytes.getvalue()

    doc = fitz.open()
    page = doc.new_page(width=612, height=792)

    # Insert image into page rect
    img_rect = fitz.Rect(100, 150, 300, 300)
    page.insert_image(img_rect, stream=img_data)

    # Insert caption below figure
    page.insert_text((100, 325), "Figure 1: Cross-modal verification pipeline diagram.", fontsize=11)

    doc.save(str(pdf_path))
    doc.close()
    return str(pdf_path)


def test_figure_extraction(pdf_with_figure: str, tmp_path: Path):
    figures_out = tmp_path / "figures"
    figures = extract_pdf_document_figures(
        pdf_path=pdf_with_figure,
        document_id="doc_fig_test",
        output_dir=str(figures_out),
        min_width=50,
        min_height=50,
    )

    assert len(figures) == 1
    fig = figures[0]
    assert fig.page == 1
    assert fig.figure_id == "doc_fig_test_p1_fig_01"
    assert Path(fig.image_path).is_file()
    assert fig.caption is not None
    assert "Figure 1" in fig.caption
    assert fig.bounding_box.x0 >= 95
    assert fig.bounding_box.y0 >= 145
