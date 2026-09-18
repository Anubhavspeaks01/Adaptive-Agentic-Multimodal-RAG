"""Structured table extraction and formatting.

Detects tables using PyMuPDF's layout table finder, extracts cell matrices,
generates clean Markdown and CSV formats, and associates table captions.
"""

import csv
import io
import re
from typing import List, Optional
import fitz  # PyMuPDF
from tabulate import tabulate
from ingestion.schemas import BoundingBox, ExtractedTable

TABLE_CAPTION_PATTERN = re.compile(
    r"^(Table\s+\d+[:\.\-]?\s*.+)",
    re.IGNORECASE,
)


def _format_markdown(headers: List[str], rows: List[List[str]]) -> str:
    """Format table data into clean GitHub-flavored markdown."""
    clean_headers = [h.strip() if h else f"Col_{i+1}" for i, h in enumerate(headers)]
    clean_rows = []
    for r in rows:
        clean_rows.append([str(c).replace("\n", " ").strip() if c is not None else "" for c in r])
    return tabulate(clean_rows, headers=clean_headers, tablefmt="github")


def _format_csv(headers: List[str], rows: List[List[str]]) -> str:
    """Format table data into standard comma-separated CSV."""
    output = io.StringIO()
    writer = csv.writer(output)
    if headers:
        writer.writerow([h.replace("\n", " ").strip() for h in headers])
    for r in rows:
        writer.writerow([str(c).replace("\n", " ").strip() if c is not None else "" for c in r])
    return output.getvalue().strip()


def _find_table_caption(
    page: fitz.Page,
    table_bbox: fitz.Rect,
    vertical_margin: float = 70.0,
) -> Optional[str]:
    """Scan text blocks immediately above or below the table bounding box to associate table captions."""
    blocks = page.get_text("blocks")
    closest_caption = None
    min_distance = float("inf")

    for b in blocks:
        text = b[4].strip()
        match = TABLE_CAPTION_PATTERN.search(text)
        if match:
            caption_text = match.group(1).replace("\n", " ").strip()
            # Check if caption is within vertical proximity (above or below table)
            dist_above = table_bbox.y0 - b[3]  # Distance if caption is above
            dist_below = b[1] - table_bbox.y1  # Distance if caption is below

            if 0 <= dist_above <= vertical_margin and dist_above < min_distance:
                min_distance = dist_above
                closest_caption = caption_text
            elif 0 <= dist_below <= vertical_margin and dist_below < min_distance:
                min_distance = dist_below
                closest_caption = caption_text

    return closest_caption


def extract_page_tables(page: fitz.Page, page_num: int) -> List[ExtractedTable]:
    """Extract all tabular structures on a single page."""
    tables_result = page.find_tables()
    extracted_tables: List[ExtractedTable] = []
    page_rect = page.rect

    for idx, tab in enumerate(tables_result):
        table_id = f"p{page_num}_tbl_{idx+1:02d}"
        bbox_rect = fitz.Rect(tab.bbox)

        raw_data = tab.extract()
        if not raw_data:
            continue

        # Header detection
        headers = []
        rows = []
        if len(raw_data) >= 1:
            headers = [str(c or "").strip() for c in raw_data[0]]
            rows = raw_data[1:]
        else:
            rows = raw_data

        markdown_str = _format_markdown(headers, rows)
        csv_str = _format_csv(headers, rows)
        caption = _find_table_caption(page, bbox_rect)

        bounding_box = BoundingBox(
            x0=round(bbox_rect.x0, 2),
            y0=round(bbox_rect.y0, 2),
            x1=round(bbox_rect.x1, 2),
            y1=round(bbox_rect.y1, 2),
            page_width=round(page_rect.width, 2),
            page_height=round(page_rect.height, 2),
        )

        extracted_tables.append(
            ExtractedTable(
                table_id=table_id,
                page=page_num,
                bounding_box=bounding_box,
                headers=headers,
                rows=[[str(c or "").strip() for c in r] for r in rows],
                raw_csv=csv_str,
                markdown=markdown_str,
                caption=caption,
                num_rows=len(rows),
                num_cols=len(headers) if headers else (len(rows[0]) if rows else 0),
            )
        )

    return extracted_tables


def extract_pdf_document_tables(pdf_path: str) -> List[ExtractedTable]:
    """Extract all tables across the full PDF document."""
    doc = fitz.open(pdf_path)
    all_tables: List[ExtractedTable] = []

    for page_idx, page in enumerate(doc):
        page_num = page_idx + 1
        tables = extract_page_tables(page, page_num)
        all_tables.extend(tables)

    doc.close()
    return all_tables
