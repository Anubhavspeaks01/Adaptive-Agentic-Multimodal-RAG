"""Unit tests for table extraction and formatting."""

from pathlib import Path
import fitz
import pytest
from ingestion.table_extractor import (
    _format_csv,
    _format_markdown,
    extract_pdf_document_tables,
)


def test_format_markdown_and_csv():
    headers = ["Model", "Accuracy", "Recall"]
    rows = [["B1", "80.5", "0.75"], ["B2", "91.2", "0.88"]]

    md = _format_markdown(headers, rows)
    assert "Model" in md
    assert "Accuracy" in md
    assert "Recall" in md
    assert "91.2" in md

    csv_str = _format_csv(headers, rows)
    lines = csv_str.splitlines()
    assert lines[0] == "Model,Accuracy,Recall"
    assert lines[1] == "B1,80.5,0.75"
    assert lines[2] == "B2,91.2,0.88"


def test_table_extraction_from_pdf(tmp_path: Path):
    pdf_path = tmp_path / "table_test.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)

    page.insert_text((54, 50), "Table 1: Benchmark Comparison Results", fontsize=12)

    # Draw table border lines so PyMuPDF's lattice table finder identifies it
    x0, y0, x1, y1 = 54, 70, 400, 150
    # Outer rectangle
    page.draw_rect(fitz.Rect(x0, y0, x1, y1), color=(0, 0, 0), width=1)
    # Horizontal line between header and data
    page.draw_line(fitz.Point(x0, 100), fitz.Point(x1, 100), color=(0, 0, 0), width=1)
    # Vertical line between column 1 and column 2
    page.draw_line(fitz.Point(200, y0), fitz.Point(200, y1), color=(0, 0, 0), width=1)

    # Insert cell texts
    page.insert_text((60, 90), "Metric", fontsize=10)
    page.insert_text((210, 90), "Score", fontsize=10)
    page.insert_text((60, 130), "Recall@5", fontsize=10)
    page.insert_text((210, 130), "0.92", fontsize=10)

    doc.save(str(pdf_path))
    doc.close()

    tables = extract_pdf_document_tables(str(pdf_path))
    assert len(tables) >= 1
    table = tables[0]
    assert table.page == 1
    assert "Table 1" in (table.caption or "")
    assert table.bounding_box.x0 <= 60
