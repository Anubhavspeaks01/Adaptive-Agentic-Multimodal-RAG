"""Structured table extraction and formatting.

Detects tables using PyMuPDF's layout table finder with automatic `pdfplumber` fallback
for borderless/scientific tables, cleans cell matrices, formats Markdown/CSV, and links captions.
"""

import csv
import io
import logging
import re
from typing import List, Optional, Tuple
import fitz  # PyMuPDF
from tabulate import tabulate
from ingestion.schemas import BoundingBox, ExtractedTable

logger = logging.getLogger(__name__)

TABLE_CAPTION_PATTERN = re.compile(
    r"^((?:Table|Tab\.)\s+\d+[:\.\-]?\s*.+)",
    re.IGNORECASE,
)


def _format_markdown(headers: List[str], rows: List[List[str]]) -> str:
    """Format table data into clean GitHub-flavored markdown."""
    clean_headers = [h.replace("\n", " ").strip() if h else f"Col_{i+1}" for i, h in enumerate(headers)]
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
    vertical_margin: float = 80.0,
) -> Optional[str]:
    """Scan text blocks immediately above or below the table bounding box to associate captions."""
    blocks = page.get_text("blocks")
    closest_caption = None
    min_distance = float("inf")

    for b in blocks:
        text = b[4].strip()
        match = TABLE_CAPTION_PATTERN.search(text)
        if match:
            caption_text = match.group(1).replace("\n", " ").strip()
            dist_above = table_bbox.y0 - b[3]
            dist_below = b[1] - table_bbox.y1

            if 0 <= dist_above <= vertical_margin and dist_above < min_distance:
                min_distance = dist_above
                closest_caption = caption_text
            elif 0 <= dist_below <= vertical_margin and dist_below < min_distance:
                min_distance = dist_below
                closest_caption = caption_text

    return closest_caption


def _clean_raw_matrix(raw_data: List[List[Optional[str]]]) -> Tuple[List[str], List[List[str]]]:
    """Normalize extracted table matrix, stripping empty columns/rows and merging empty header rows."""
    cleaned_rows: List[List[str]] = []
    for row in raw_data:
        cells = [re.sub(r"\s+", " ", str(c or "")).strip() for c in row]
        if any(cells):
            cleaned_rows.append(cells)

    if not cleaned_rows:
        return [], []

    # Drop columns that are completely empty across all rows
    num_cols = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (num_cols - len(r)) for r in cleaned_rows]
    non_empty_cols = [c_idx for c_idx in range(num_cols) if any(r[c_idx] for r in padded)]
    if not non_empty_cols:
        return [], []

    normalized = [[r[c_idx] for c_idx in non_empty_cols] for r in padded]
    headers = [h if h else f"Col_{i+1}" for i, h in enumerate(normalized[0])]
    rows = normalized[1:]
    return headers, rows


def _boxes_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float], iou_thresh: float = 0.4) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1.0, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1.0, (bx1 - bx0) * (by1 - by0))
    return (inter / min(area_a, area_b)) >= iou_thresh


def extract_page_tables(
    page: fitz.Page,
    page_num: int,
    strategy: str = "auto",
    plumber_page=None,
) -> List[ExtractedTable]:
    """Extract all tabular structures on a single page using PyMuPDF and optional pdfplumber fallback."""
    extracted_tables: List[ExtractedTable] = []
    seen_bboxes: List[Tuple[float, float, float, float]] = []
    page_rect = page.rect
    tbl_idx = 1

    # 1. PyMuPDF native table finder
    if strategy in ("auto", "native"):
        try:
            tables_result = page.find_tables()
            for tab in tables_result:
                raw_data = tab.extract()
                if not raw_data:
                    continue
                headers, rows = _clean_raw_matrix(raw_data)
                if not headers or (len(rows) == 0 and len(headers) <= 1):
                    continue

                bbox_rect = fitz.Rect(tab.bbox)
                bbox_tuple = (bbox_rect.x0, bbox_rect.y0, bbox_rect.x1, bbox_rect.y1)
                seen_bboxes.append(bbox_tuple)

                table_id = f"p{page_num}_tbl_{tbl_idx:02d}"
                tbl_idx += 1

                extracted_tables.append(
                    ExtractedTable(
                        table_id=table_id,
                        page=page_num,
                        bounding_box=BoundingBox(
                            x0=round(bbox_rect.x0, 2),
                            y0=round(bbox_rect.y0, 2),
                            x1=round(bbox_rect.x1, 2),
                            y1=round(bbox_rect.y1, 2),
                            page_width=round(page_rect.width, 2),
                            page_height=round(page_rect.height, 2),
                        ),
                        headers=headers,
                        rows=rows,
                        raw_csv=_format_csv(headers, rows),
                        markdown=_format_markdown(headers, rows),
                        caption=_find_table_caption(page, bbox_rect),
                        num_rows=len(rows),
                        num_cols=len(headers),
                    )
                )
        except Exception as e:
            logger.debug(f"PyMuPDF table finder error on page {page_num}: {e}")

    # 2. pdfplumber fallback for borderless / academic booktabs tables
    if strategy in ("auto", "pdfplumber") and plumber_page is not None:
        try:
            plumber_tables = plumber_page.find_tables(
                table_settings={"vertical_strategy": "text", "horizontal_strategy": "text"}
            )
            for p_tab in plumber_tables:
                raw_data = p_tab.extract()
                if not raw_data or len(raw_data) < 2:
                    continue
                headers, rows = _clean_raw_matrix(raw_data)
                if len(headers) < 2 or len(rows) < 1:
                    continue

                bbox_tuple = tuple(p_tab.bbox)
                if any(_boxes_overlap(bbox_tuple, sb) for sb in seen_bboxes):
                    continue

                bbox_rect = fitz.Rect(bbox_tuple)
                caption = _find_table_caption(page, bbox_rect)
                # Guard against false-positive prose columns unless caption or numeric density confirms table
                numeric_cells = sum(1 for r in rows for c in r if re.search(r"\d", c))
                if not caption and numeric_cells < 2:
                    continue

                seen_bboxes.append(bbox_tuple)
                table_id = f"p{page_num}_tbl_{tbl_idx:02d}"
                tbl_idx += 1

                extracted_tables.append(
                    ExtractedTable(
                        table_id=table_id,
                        page=page_num,
                        bounding_box=BoundingBox(
                            x0=round(bbox_rect.x0, 2),
                            y0=round(bbox_rect.y0, 2),
                            x1=round(bbox_rect.x1, 2),
                            y1=round(bbox_rect.y1, 2),
                            page_width=round(page_rect.width, 2),
                            page_height=round(page_rect.height, 2),
                        ),
                        headers=headers,
                        rows=rows,
                        raw_csv=_format_csv(headers, rows),
                        markdown=_format_markdown(headers, rows),
                        caption=caption,
                        num_rows=len(rows),
                        num_cols=len(headers),
                    )
                )
        except Exception as e:
            logger.debug(f"pdfplumber fallback skipped on page {page_num}: {e}")

    return extracted_tables


def extract_pdf_document_tables(pdf_path: str, strategy: str = "auto") -> List[ExtractedTable]:
    """Extract all tables across the full PDF document."""
    doc = fitz.open(pdf_path)
    all_tables: List[ExtractedTable] = []

    plumber_doc = None
    if strategy in ("auto", "pdfplumber"):
        try:
            import pdfplumber
            plumber_doc = pdfplumber.open(pdf_path)
        except Exception:
            plumber_doc = None

    try:
        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1
            p_page = plumber_doc.pages[page_idx] if plumber_doc and page_idx < len(plumber_doc.pages) else None
            tables = extract_page_tables(page, page_num, strategy=strategy, plumber_page=p_page)
            all_tables.extend(tables)
    finally:
        doc.close()
        if plumber_doc is not None:
            plumber_doc.close()

    return all_tables
